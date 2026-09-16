#!/usr/bin/env python3
"""run_training_pipeline.py -- roda o treino completo da matriz B em
sequencia: 0_link_samples -> 1_run_vbal (+ 2b em paralelo, se hidrometeoros)
-> 2a_run_hdiag_var -> 2c_modify_diagnostics -> 3_run_nicas_split ->
4_merge_nicas -> 5_SO -> 6_dirac.

ESTE RUNNER E A UNICA FONTE DE CONFIGURACAO do treino -- periodo das
amostras, datas do ciclo, diretorios, numero de tasks da calibracao,
hidrometeoros liga/desliga -- tudo no bloco CONFIGURACAO abaixo, repassado
explicitamente para cada etapa (mesmo principio do prep/run_prep_pipeline.py).
Para rodar, edite o bloco abaixo e execute, ou sobrescreva pela linha de
comando (--help) para testes pontuais.

DIFERENCA FUNDAMENTAL EM RELACAO AO RUNNER DE PRE-PROCESSAMENTO: os scripts
de treino nao rodam a calibracao/DA no proprio processo -- eles GERAM a
configuracao e submetem um (ou varios) job(s) PBS que rodam em background
no cluster. Chamar cada script em sequencia sem esperar o job terminar
deixaria a etapa seguinte tentando ler arquivos que ainda nao existem. Por
isso este runner, depois de cada etapa que submete PBS, DETECTA os job IDs
novos (via job_id*.txt escritos pelo proprio script, com timestamp desta
execucao) e FICA ESPERANDO (polling `qstat -f`) ate todos terminarem antes
de seguir para a proxima etapa -- e so ai confere se os arquivos de saida
esperados realmente apareceram, antes de prosseguir.

EFICIENCIA: a arvore de dependencia real do pipeline NAO e uma corrente
unica. 2b_run_hdiag_var_hydrometeors so depende das amostras cruas (etapa
0) -- NAO do VBAL (etapa 1) -- entao e submetido em paralelo com a etapa
1, e so entao o runner espera os dois job(s) juntos antes de seguir para
2a (que sim depende do VBAL). Da mesma forma, 5_SO e 6_dirac (ambos so
dependem do NICAS mesclado da etapa 4) sao submetidos juntos e esperados
juntos no final. Isso corta tempo de fila/execucao real sem mudar nenhum
resultado.

NUMERO DE MEMBROS: NUNCA passado por este runner -- cada script (1, 2a,
2b) AUTO-DETECTA quantas amostras existem de verdade em disco (ver
--nmembers de cada um). Funciona igual com 2, 4, 32 ou os 32 completos,
sem editar nada aqui.

NUMERO DE RANKS/CORES DO BUMP: idem -- os scripts consumidores (4, 5, 6)
AUTO-DETECTAM quantos ranks VBAL/NICAS foram calibrados a partir dos
proprios nomes de arquivo (ver mpas_common.detect_bump_pad). So o NTASKS
usado nas PROPRIAS calibracoes (1/2a/3) precisa ser combinado aqui, uma
vez, no bloco CONFIGURACAO -- mude e toda a cadeia usa o novo valor.

HIDROMETEOROS: um unico toggle (WITH_HYDROMETEORS / --with-hydrometeors,
mesmo nome e principio do prep/run_prep_pipeline.py) liga/desliga 2b e
repassa --include-hydrometeors para 2c/3/4. Se desligado (default), essas
etapas rodam exatamente como a producao atual (so as 5 variaveis do
grupo 1).

USO
---
    python3 run_training_pipeline.py
    python3 run_training_pipeline.py --bg-idate 2025122900 --analysis-date 2025123100 \\
        --vdate-start 2025122900 --vdate-end 2026013000
    python3 run_training_pipeline.py --with-hydrometeors
    python3 run_training_pipeline.py --skip-so --skip-dirac   # so a B, sem os testes de diagnostico
"""

# =====================================================================
# CONFIGURACAO -- edite aqui antes de rodar. Nada disso precisa ser
# alterado em nenhum outro arquivo: tudo e repassado explicitamente aos
# scripts 0/1/2a/2b/2c/3/4/5/6 a partir daqui.
# =====================================================================

# ---- periodo das amostras (0_link_samples) -- YYYYMMDDHH -------------
VDATE_START = "2025122900"
VDATE_END = "2026013100"

# ---- ciclo de treino (1, 2a, 2b, 3, 6) -- YYYYMMDDHH -------------------
BG_IDATE = "2025122900"        # idate da rodada PREV_MPAS que fornece o background
ANALYSIS_DATE = "2025123100"   # valid time do background / data do init.nc

# ---- ciclo do teste Single-Obs (5) -- None = usa ANALYSIS_DATE --------
SO_CICLO = None

# ---- malha / decomposicao ---------------------------------------------
RES = "163842"
NTASKS = 64   # usado nas calibracoes (1, 2a, 3); 5/6 tem seus proprios --np/--ntasks de execucao

# ---- hidrometeoros: toggle unico (mesmo nome do prep runner) ----------
WITH_HYDROMETEORS = False

# ---- quais etapas de diagnostico rodar (a B em si termina na etapa 4) -
RUN_SO = True
RUN_DIRAC = True

# ---- polling dos jobs PBS ----------------------------------------------
POLL_INTERVAL_SECONDS = 60
JOB_TIMEOUT_HOURS = None   # None = sem limite (fica esperando indefinidamente)

# ---- logs ---------------------------------------------------------------
LOG_DIR_BASE = None   # None = <DIR_GENB>/proc/logs_training_pipeline/<timestamp>/

# =====================================================================
# A partir daqui e so orquestracao -- normalmente nao precisa editar.
# =====================================================================

import argparse
import importlib.util
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# Margem de seguranca entre o timestamp capturado antes de submeter uma etapa
# e o mtime do job_id*.txt que ela escreve: etapas de submissao (prep+qsub+
# escrita do job_id) podem rodar em bem menos de 1s, e o mtime do arquivo
# pode cair no mesmo segundo (ou antes, por arredondamento/latencia do FS)
# do timestamp capturado -- sem a margem, collect_new_job_ids() descarta o
# job como "nao-novo" e o pipeline segue sem esperar por ele (visto na
# pratica: etapa terminou em "0s" e o job real ficou orfao do polling).
JOB_ID_MTIME_MARGIN_S = 5


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_link_samples = _load_module("link_samples", "0_link_samples.py")
DIR_GENB = _link_samples.DIR_GENB


def check_dependencies() -> None:
    missing = []
    for pkg in ("netCDF4", "numpy"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print("ERRO: pacotes Python ausentes:", ", ".join(missing))
        print(f"Instale com: pip install {' '.join(missing)}")
        sys.exit(1)
    print("Dependencias OK: netCDF4, numpy")


def print_environment_banner(log_dir: Path, args: argparse.Namespace) -> None:
    lines = [
        f"Iniciado em          : {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Python               : {sys.executable} ({sys.version.split()[0]})",
        f"Diretorio de scripts : {SCRIPT_DIR}",
        f"Diretorio de logs    : {log_dir}",
        f"DIR_GENB             : {args.dir_genb}",
        f"VDATE_START/END      : {args.vdate_start} .. {args.vdate_end}",
        f"BG_IDATE             : {args.bg_idate}",
        f"ANALYSIS_DATE        : {args.analysis_date}",
        f"SO_CICLO             : {args.so_ciclo}",
        f"RES / NTASKS         : {args.res} / {args.ntasks}",
        f"WITH_HYDROMETEORS    : {args.with_hydrometeors}",
        f"RUN_SO / RUN_DIRAC   : {args.run_so} / {args.run_dirac}",
        f"POLL_INTERVAL        : {args.poll_interval}s",
        f"JOB_TIMEOUT_HOURS    : {args.job_timeout_hours}",
        f"NO_SUBMIT            : {args.no_submit}",
        f"SKIP_VBAL            : {args.skip_vbal}",
    ]
    print("=" * 70)
    print("run_training_pipeline -- configuracao desta execucao")
    print("=" * 70)
    for line in lines:
        print(line)
    print("=" * 70)

    banner_log = log_dir / "00_environment.log"
    banner_log.parent.mkdir(parents=True, exist_ok=True)
    banner_log.write_text("\n".join(lines) + "\n")


def run_step(step_label: str, script_args: list, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print()
    print("=" * 70)
    print(f"[{step_label}]")
    print(f"log: {log_path}")
    print("=" * 70)
    cmd_line = " ".join(script_args)
    print("$", cmd_line)

    t0 = time.time()
    with open(log_path, "w") as logf:
        logf.write(f"$ {cmd_line}\n\n")
        logf.flush()
        proc = subprocess.Popen(
            [sys.executable, *script_args],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="")
            logf.write(line)
            logf.flush()
        proc.wait()
        returncode = proc.returncode

    elapsed = time.time() - t0
    if returncode != 0:
        sys.exit(f"\nERRO: etapa '{step_label}' falhou (codigo {returncode}) apos {elapsed:.0f}s "
                  f"-- pipeline interrompido. Ver log: {log_path}")
    print(f"[OK] {step_label} -- {elapsed:.0f}s (log: {log_path})")


def collect_new_job_ids(glob_root: Path, glob_pattern: str, since: float) -> list:
    """Acha job_id*.txt escritos DEPOIS de `since` (timestamp antes de
    submeter esta etapa) -- evita pegar um job_id.txt velho de uma rodada
    anterior no mesmo diretorio."""
    jobids = []
    for f in glob_root.glob(glob_pattern):
        if f.stat().st_mtime >= since:
            jid = f.read_text().strip()
            if jid:
                jobids.append(jid)
    return jobids


def qstat_job_state(jobid: str) -> str:
    """Retorna 'C'/'F' (terminado), o estado real (Q/R/H/E/...), ou 'C' se
    o job nem aparece mais no qstat (comum: fila purga jobs concluidos)."""
    result = subprocess.run(["qstat", "-f", jobid], capture_output=True, text=True)
    if result.returncode != 0:
        return "C"
    for line in result.stdout.splitlines():
        line = line.strip()
        if line.startswith("job_state"):
            return line.split("=")[-1].strip()
    return "C"


def wait_for_jobs(jobids: list, poll_interval: int, timeout_hours) -> None:
    if not jobids:
        print("Nenhum job PBS novo nesta etapa (execucao sincrona, ou pulo gracioso -- ok).")
        return
    print(f"Aguardando {len(jobids)} job(s) PBS: {', '.join(jobids)}")
    pending = set(jobids)
    t0 = time.time()
    while pending:
        if timeout_hours is not None and (time.time() - t0) > timeout_hours * 3600:
            sys.exit(f"ERRO: timeout de {timeout_hours}h esperando job(s): {', '.join(sorted(pending))}")
        time.sleep(poll_interval)
        pending = {jid for jid in pending if qstat_job_state(jid) not in ("C", "F")}
        if pending:
            print(f"  ainda rodando ({datetime.now():%H:%M:%S}): {', '.join(sorted(pending))}")
    print(f"Todos os job(s) desta etapa terminaram ({time.time() - t0:.0f}s de espera).")


def verify_outputs(paths: list, step_label: str) -> None:
    """Confere se as saidas esperadas existem. Roda IGUAL em modo
    --no-submit: se as saidas ja existirem de uma rodada real anterior,
    passa normalmente (o pipeline pode continuar sobre elas); se nao
    existirem, falha com uma mensagem clara -- e o resultado honesto e
    esperado de pedir --no-submit num ambiente sem nenhuma saida real
    ainda (as etapas seguintes genuinamente nao tem o que consumir)."""
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        print(f"\nERRO: etapa '{step_label}' terminou mas as saidas esperadas nao apareceram:")
        for p in missing:
            print(f"  {p}")
        sys.exit("Pipeline interrompido -- confira o log da etapa e o runlog do job no cluster.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vdate-start", default=VDATE_START)
    p.add_argument("--vdate-end", default=VDATE_END)
    p.add_argument("--bg-idate", default=BG_IDATE)
    p.add_argument("--analysis-date", default=ANALYSIS_DATE)
    p.add_argument("--so-ciclo", default=SO_CICLO,
                    help="Ciclo do teste Single-Obs. Default: mesmo de --analysis-date.")
    p.add_argument("--res", default=RES)
    p.add_argument("--ntasks", type=int, default=NTASKS,
                    help="Usado nas calibracoes (1, 2a, 3). 5/6 detectam os ranks automaticamente.")
    p.add_argument("--with-hydrometeors", action="store_true", default=WITH_HYDROMETEORS)
    p.add_argument("--skip-vbal", action="store_true",
                    help="Pula a submissao da etapa 1/2b (VBAL, + hidrometeoros) -- use para "
                         "retomar o pipeline quando mpas_vbal.nc de uma rodada anterior (ou de "
                         "um job PBS ainda em andamento/ja concluido) ja existe. So confere se "
                         "a saida esperada esta la (mesma logica do --no-submit) e segue para "
                         "a etapa 2a; NAO resubmete nada.")
    p.add_argument("--no-so", dest="run_so", action="store_false", default=RUN_SO)
    p.add_argument("--no-dirac", dest="run_dirac", action="store_false", default=RUN_DIRAC)
    p.add_argument("--skip-so", dest="run_so", action="store_false")
    p.add_argument("--skip-dirac", dest="run_dirac", action="store_false")
    p.add_argument("--dir-genb", default=DIR_GENB)
    p.add_argument("--poll-interval", type=int, default=POLL_INTERVAL_SECONDS)
    p.add_argument("--job-timeout-hours", type=float, default=JOB_TIMEOUT_HOURS)
    p.add_argument("--log-dir", default=LOG_DIR_BASE,
                    help="Default: <DIR_GENB>/proc/logs_training_pipeline/<timestamp>/")
    p.add_argument("--no-submit", action="store_true",
                    help="Repassa --no-submit para todas as etapas que submetem PBS (1, 2b, 3, 5, 6) "
                         "e usa --no-submit tambem na 4 (em vez de --run-now) -- prepara tudo "
                         "(diretorios/YAML/PBS) sem enfileirar nada de verdade, para testar a "
                         "orquestracao/argumentos. As etapas 0 e 2c continuam rodando de verdade "
                         "(nao submetem PBS, sao rapidas e idempotentes).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.so_ciclo = args.so_ciclo or args.analysis_date
    so_ciclo = args.so_ciclo

    log_dir = (Path(args.log_dir) if args.log_dir
               else Path(args.dir_genb) / "proc" / "logs_training_pipeline" / datetime.now().strftime("%Y%m%d_%H%M%S"))

    print_environment_banner(log_dir, args)
    check_dependencies()

    dir_proc = Path(args.dir_genb) / "proc"

    # ---- 0) link_samples (sincrono) ----
    run_step(
        "0/8 link_samples",
        [str(SCRIPT_DIR / "0_link_samples.py"),
         "--vdate-start", args.vdate_start, "--vdate-end", args.vdate_end,
         "--samples-dir", str(dir_proc / "samples")],
        log_dir / "0_link_samples.log",
    )

    # ---- 1) run_vbal (+ 2b em paralelo, se hidrometeoros) ----
    jobs_step1, jobs_step2b = [], []
    if args.skip_vbal:
        print("\n--skip-vbal ativo: pulando submissao de 1/8 (e 2b, se aplicavel) -- "
              "assumindo mpas_vbal.nc de uma rodada/job anterior.")
    else:
        t_submit = time.time() - JOB_ID_MTIME_MARGIN_S
        step1_args = [str(SCRIPT_DIR / "1_run_vbal.py"),
                      "--bg-idate", args.bg_idate, "--analysis-date", args.analysis_date,
                      "--ntasks", str(args.ntasks), "--res", args.res, "--dir-genb", args.dir_genb]
        if args.no_submit:
            step1_args.append("--no-submit")
        run_step("1/8 run_vbal (calibra VBAL)", step1_args, log_dir / "1_run_vbal.log")
        jobs_step1 = collect_new_job_ids(dir_proc / "VBAL", "job_id_vbal.txt", t_submit)

        if args.with_hydrometeors:
            step2b_args = [str(SCRIPT_DIR / "2b_run_hdiag_var_hydrometeors.py"),
                           "--bg-idate", args.bg_idate, "--res", args.res, "--dir-genb", args.dir_genb]
            if args.no_submit:
                step2b_args.append("--no-submit")
            run_step("2b/8 hdiag_var hidrometeoros (em paralelo com 1)", step2b_args,
                      log_dir / "2b_run_hdiag_var_hydrometeors.log")
            jobs_step2b = collect_new_job_ids(dir_proc / "HDIAG_VAR" / "vargroup2", "job_id.txt", t_submit)

    wait_for_jobs(jobs_step1 + jobs_step2b, args.poll_interval, args.job_timeout_hours)
    verify_outputs([dir_proc / "VBAL" / "mpas_vbal.nc"], "1) run_vbal")

    # ---- 2a) hdiag_var grupo 1 ----
    t_submit = time.time() - JOB_ID_MTIME_MARGIN_S
    step2a_args = [str(SCRIPT_DIR / "2a_run_hdiag_var.py"),
                    "--bg-idate", args.bg_idate, "--analysis-date", args.analysis_date,
                    "--ntasks", str(args.ntasks), "--res", args.res, "--dir-genb", args.dir_genb]
    if args.no_submit:
        step2a_args.append("--no-submit")
    run_step("2a/8 hdiag_var grupo1", step2a_args, log_dir / "2a_run_hdiag_var.log")
    jobs_step2a = collect_new_job_ids(dir_proc / "HDIAG_VAR" / "vargroup1", "job_id.txt", t_submit)
    wait_for_jobs(jobs_step2a, args.poll_interval, args.job_timeout_hours)
    verify_outputs([
        dir_proc / "HDIAG_VAR" / "vargroup1" / "mpas.stddev.nc",
        dir_proc / "HDIAG_VAR" / "vargroup1" / "mpas.cor_rh.nc",
        dir_proc / "HDIAG_VAR" / "vargroup1" / "mpas.cor_rv.nc",
    ], "2a) hdiag_var grupo1")
    if args.with_hydrometeors:
        verify_outputs([dir_proc / "HDIAG_VAR" / "vargroup2" / "mpas.stddev.nc"], "2b) hdiag_var hidrometeoros")

    # ---- 2c) modify_diagnostics (sincrono) ----
    step2c_args = [str(SCRIPT_DIR / "2c_modify_diagnostics.py"), "--dir-genb", args.dir_genb]
    if args.with_hydrometeors:
        step2c_args.append("--include-hydrometeors")
    run_step("2c/8 modify_diagnostics", step2c_args, log_dir / "2c_modify_diagnostics.log")
    verify_outputs([dir_proc / "HDIAG_VAR" / "merge" / "mpas.stddev.nc"], "2c) modify_diagnostics")

    # ---- 3) nicas_split (um job PBS por variavel) ----
    t_submit = time.time() - JOB_ID_MTIME_MARGIN_S
    step3_args = [str(SCRIPT_DIR / "3_run_nicas_split.py"),
                  "--bg-idate", args.bg_idate, "--analysis-date", args.analysis_date,
                  "--ntasks", str(args.ntasks), "--res", args.res, "--dir-genb", args.dir_genb]
    if args.with_hydrometeors:
        step3_args.append("--include-hydrometeors")
    if args.no_submit:
        step3_args.append("--no-submit")
    run_step("3/8 nicas_split", step3_args, log_dir / "3_run_nicas_split.log")
    jobs_step3 = collect_new_job_ids(dir_proc / "NICAS.split", "*/job_id.txt", t_submit)
    wait_for_jobs(jobs_step3, args.poll_interval, args.job_timeout_hours)
    verify_outputs([dir_proc / "NICAS.split" / "stream_function" / "mpas_nicas.nc"], "3) nicas_split")

    # ---- 4) merge_nicas: --run-now roda o merge sincrono, sem fila PBS.
    # Em --no-submit usa o --no-submit proprio do script (so prepara, nao
    # roda o merge de verdade nem enfileira nada).
    step4_args = [str(SCRIPT_DIR / "4_merge_nicas.py"), "--dir-genb", args.dir_genb]
    step4_args.append("--no-submit" if args.no_submit else "--run-now")
    if args.with_hydrometeors:
        step4_args.append("--include-hydrometeors")
    run_step("4/8 merge_nicas", step4_args, log_dir / "4_merge_nicas.log")
    verify_outputs([dir_proc / "NICAS.split" / "merge" / "mpas_nicas.nc"], "4) merge_nicas")

    # ---- 5) SO + 6) dirac (diagnosticos independentes, em paralelo) ----
    t_submit = time.time() - JOB_ID_MTIME_MARGIN_S
    jobs_step5, jobs_step6 = [], []
    if args.run_so:
        step5_args = [str(SCRIPT_DIR / "5_SO.py"), "--ciclo", so_ciclo, "--res", args.res, "--dir-genb", args.dir_genb]
        if args.no_submit:
            step5_args.append("--no-submit")
        run_step("5/8 Single-Obs Test (em paralelo com 6)", step5_args, log_dir / "5_SO.log")
        jobs_step5 = collect_new_job_ids(dir_proc / "SO", "job_id.txt", t_submit)
    if args.run_dirac:
        step6_args = [str(SCRIPT_DIR / "6_dirac.py"),
                      "--bg-idate", args.bg_idate, "--analysis-date", args.analysis_date,
                      "--res", args.res, "--dir-genb", args.dir_genb]
        if args.no_submit:
            step6_args.append("--no-submit")
        run_step("6/8 Dirac Test (em paralelo com 5)", step6_args, log_dir / "6_dirac.log")
        jobs_step6 = collect_new_job_ids(dir_proc / "Dirac", "*/job_id.txt", t_submit)
    wait_for_jobs(jobs_step5 + jobs_step6, args.poll_interval, args.job_timeout_hours)

    print()
    print("=== Pipeline de treino concluido ===")
    print(f"B matrix final em: {dir_proc}/{{VBAL,HDIAG_VAR/merge,NICAS.split/merge}}")
    print(f"Logs desta execucao em: {log_dir}")


if __name__ == "__main__":
    main()
