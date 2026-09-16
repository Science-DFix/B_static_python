#!/usr/bin/env python3
"""run_prep_pipeline.py -- roda o pre-processamento completo em sequencia.

ESCOPO
------
Porte em Python do antigo prep/run_prep_pipeline.bash. Executa, nesta ordem,
os scripts desta pasta (cada um tambem pode ser rodado sozinho -- ver o
cabecalho de cada arquivo):

    1. 1_generate_ESMF_weights.py   -- uma vez (pesos MPAS <-> lat/lon)
    2. 3_convert_uv_to_psichi.py    -- uma vez para fhr1, outra para fhr2
    3. 4_add_variables.py           -- idem, fhr1 e fhr2
    4. 5_ncdiff.py                  -- uma vez (PTB = FULL_f<fhr2> - FULL_f<fhr1>)

O antigo passo 2 do pipeline bash (gerar um NetCDF-molde para o NCL escrever
dentro) foi eliminado: o script 3 cria o NetCDF de saida diretamente, sem
precisar de template.

ESTE RUNNER E A UNICA FONTE DE CONFIGURACAO do pipeline. Todo o fluxo de
entrada -- periodo do experimento, malha, diretorios de entrada/saida,
script de ambiente a carregar -- fica declarado no bloco CONFIGURACAO logo
abaixo, e e repassado explicitamente para cada etapa (nao depende dos
defaults individuais de cada script). Para rodar, edite o bloco abaixo e
execute `python3 run_prep_pipeline.py`; os valores tambem podem ser
sobrescritos na linha de comando (--help para ver todas as opcoes), util
para testes pontuais sem editar o arquivo.

Cada etapa roda como um processo Python separado (mesmo interpretador que
executa este runner) e escreve seu proprio arquivo .log em LOG_DIR (abaixo),
alem de mostrar a saida ao vivo no terminal. Se uma etapa falhar (codigo de
saida != 0), o runner para imediatamente, reporta qual etapa e o codigo de
erro, e aponta o .log correspondente -- nao continua silenciosamente com os
passos seguintes.

DEPENDENCIAS PYTHON (instalar uma vez no ambiente Python usado no JACI)
-------------------------------------------------------------------------
    pip install netCDF4 numpy scipy

So isso. Nenhuma outra biblioteca Python e necessaria para os passos 3, 4
e 5 (nem para o proprio runner) -- checado automaticamente no inicio da
execucao. O passo 1 continua chamando NCL/ESMF de verdade (nao foi
reescrito -- ver 1_generate_ESMF_weights.py), entao para essa etapa
especifica o ambiente do JACI ainda precisa ter os modulos ncl/6.2.2 e
esmf/8.8.0-cray-turin-par disponiveis (carregados via ENV_SCRIPT, ver
abaixo). Se os pesos ESMF ja existem de uma rodada anterior, ative
SKIP_WEIGHTS para pular essa dependencia por completo.

USO
---
    python3 run_prep_pipeline.py                  # usa a configuracao abaixo
    python3 run_prep_pipeline.py --skip-weights    # pesos ESMF ja existem
    python3 run_prep_pipeline.py --idate-start 2025122900 --idate-end 2025123100  # sobrescreve so o periodo
"""

# =====================================================================
# CONFIGURACAO -- edite aqui antes de rodar. Nada disso precisa ser
# alterado em nenhum outro arquivo: tudo e repassado explicitamente aos
# scripts 1/3/4/5 a partir daqui.
# =====================================================================

# ---- periodo do experimento (YYYYMMDDHH) -----------------------------
# idate = data de INICIALIZACAO das rodadas do MPAS a processar.
# Pode ser qualquer intervalo -- de poucos dias a um ano inteiro de amostras.
IDATE_START = "2025122900"
IDATE_END = "2026013000"

# Alcances de previsao usados no metodo NMC (PTB = FULL_f<FHR2> - FULL_f<FHR1>).
FHR1 = 24
FHR2 = 48

# ---- malha MPAS / grade lat-lon auxiliar -------------------------------
MESH_ID = "x1.163842"
RES_DEG = 0.5                 # resolucao da grade lat/lon auxiliar, em graus
INTERP_METHOD = "bilinear"    # "bilinear", "patch", "conserve" ou "neareststod"

# ---- ambiente / caminhos no JACI ---------------------------------------
# ENV_SCRIPT so e usado na etapa 1 (unica que ainda depende de NCL/ESMF).
ENV_SCRIPT = "/p/projetos/satdas/diego_workdir/env_wrf_wps.bash"
DIR_WORK = "/lustre/projetos/satdas/diego_workdir/SOURCE/dataout/GEN_B_PYTHON/BTRAIN_PREP"
DIR_PREV = "/lustre/projetos/satdas/diego_workdir/SOURCE/dataout/PREV_MPAS"
ESMF_WEIGHTS_DIR = f"{DIR_WORK}/ESMF_weights"
OUTPUT_DIR = f"{DIR_WORK}/output"

# ---- logs -----------------------------------------------------------------
# Um arquivo .log por etapa executada (nome inclui a etapa e o fhr, quando
# aplicavel). Tambem serve de historico: nao e sobrescrito entre reexecucoes
# no mesmo dia -- cada rodada do runner grava num subdiretorio com timestamp.
LOG_DIR_BASE = f"{DIR_WORK}/logs_prep_pipeline"

# ---- controle de execucao ---------------------------------------------
SKIP_WEIGHTS = False   # True se os pesos ESMF ja existem de uma rodada anterior

# LIGA/DESLIGA hidrometeoros (qc/qi/qr/qs/qg) em TODA a matriz B -- decide
# em que escala a matriz vai ser treinada (so vento/massa vs. tambem
# microfisica). Um unico toggle aqui basta: repassado como
# --with-hydrometeors para 4_add_variables.py (unica etapa do
# pre-processamento que precisa saber disso -- 5_ncdiff.py ja generaliza
# para qualquer variavel presente). Do lado do treino, os scripts
# 2b_run_hdiag_var_hydrometeors.py e 2c_modify_diagnostics.py se
# autodetectam a partir da presenca dessas variaveis nas amostras -- nao
# precisam ser avisados separadamente, mas o 2c ainda exige
# --include-hydrometeors explicito por seguranca (evita mesclar
# hidrometeoros achando que so tem ruido/lixo de uma rodada antiga).
WITH_HYDROMETEORS = False

# =====================================================================
# A partir daqui e so orquestracao -- normalmente nao precisa editar.
# =====================================================================

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REQUIRED_PACKAGES = ["netCDF4", "numpy", "scipy"]


def check_dependencies() -> None:
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print("ERRO: pacotes Python ausentes:", ", ".join(missing))
        print(f"Instale com: pip install {' '.join(missing)}")
        sys.exit(1)
    print(f"Dependencias OK: {', '.join(REQUIRED_PACKAGES)}")


def print_environment_banner(log_dir: Path, args: argparse.Namespace) -> None:
    lines = [
        f"Iniciado em         : {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Python              : {sys.executable} ({sys.version.split()[0]})",
        f"Diretorio de scripts: {SCRIPT_DIR}",
        f"Diretorio de logs   : {log_dir}",
        f"IDATE_START/END     : {args.idate_start} .. {args.idate_end}  (fhr1={args.fhr1}, fhr2={args.fhr2})",
        f"MESH_ID / RES_DEG   : {args.mesh_id} / {args.res_deg} deg ({args.interp_method})",
        f"DIR_WORK            : {args.dir_work}",
        f"DIR_PREV            : {args.dir_prev}",
        f"ESMF_WEIGHTS_DIR    : {args.esmf_weights_dir}",
        f"OUTPUT_DIR          : {args.output_dir}",
        f"ENV_SCRIPT (etapa 1): {args.env_script}",
        f"SKIP_WEIGHTS        : {args.skip_weights}",
        f"WITH_HYDROMETEORS   : {args.with_hydrometeors}",
    ]
    print("=" * 70)
    print("run_prep_pipeline -- configuracao desta execucao")
    print("=" * 70)
    for line in lines:
        print(line)
    print("=" * 70)

    banner_log = log_dir / "00_environment.log"
    banner_log.parent.mkdir(parents=True, exist_ok=True)
    banner_log.write_text("\n".join(lines) + "\n")


def latlon_tag_from_res(res_deg: float) -> str:
    """Mesma convencao de nome usada em 1_generate_ESMF_weights.py (_fmt)."""
    return f"{res_deg:.10g}".replace(".", "p")


def run_step(step_num: int, total_steps: int, description: str, script_args: list, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print()
    print("=" * 70)
    print(f"[{step_num}/{total_steps}] {description}")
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
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="")
            logf.write(line)
            logf.flush()
        proc.wait()
        returncode = proc.returncode

    elapsed = time.time() - t0
    if returncode != 0:
        sys.exit(
            f"\nERRO: etapa '{description}' falhou (codigo {returncode}) "
            f"apos {elapsed:.0f}s -- pipeline interrompido. Ver log: {log_path}"
        )
    print(f"[OK] {description} -- {elapsed:.0f}s (log: {log_path})")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--idate-start", default=IDATE_START, help="YYYYMMDDHH")
    p.add_argument("--idate-end", default=IDATE_END, help="YYYYMMDDHH")
    p.add_argument("--fhr1", type=int, default=FHR1)
    p.add_argument("--fhr2", type=int, default=FHR2)

    p.add_argument("--mesh-id", default=MESH_ID)
    p.add_argument("--res-deg", type=float, default=RES_DEG)
    p.add_argument("--interp-method", default=INTERP_METHOD,
                    choices=["bilinear", "patch", "conserve", "neareststod"])

    p.add_argument("--env-script", default=ENV_SCRIPT)
    p.add_argument("--dir-work", default=DIR_WORK)
    p.add_argument("--dir-prev", default=DIR_PREV)
    p.add_argument("--esmf-weights-dir", default=ESMF_WEIGHTS_DIR)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--log-dir", default=None,
                    help="Default: <DIR_WORK>/logs_prep_pipeline/<timestamp>/")

    p.add_argument("--skip-weights", action="store_true", default=SKIP_WEIGHTS,
                    help="Pula a etapa 1 (pesos ESMF) -- use se os pesos ja existem")
    p.add_argument("--with-hydrometeors", action="store_true", default=WITH_HYDROMETEORS,
                    help="Inclui qc/qi/qr/qs/qg na matriz B (default: desligado). "
                         "Repassado para 4_add_variables.py; ver docstring de WITH_HYDROMETEORS acima.")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    log_dir = Path(args.log_dir) if args.log_dir else Path(LOG_DIR_BASE) / datetime.now().strftime("%Y%m%d_%H%M%S")

    print_environment_banner(log_dir, args)
    check_dependencies()

    latlon_tag = latlon_tag_from_res(args.res_deg)
    total_steps = (0 if args.skip_weights else 1) + 2 + 2 + 1
    step_n = 1

    if not args.skip_weights:
        run_step(
            step_n, total_steps, "Pesos ESMF (MPAS <-> lat/lon)",
            [
                str(SCRIPT_DIR / "1_generate_ESMF_weights.py"),
                "--mesh-id", args.mesh_id,
                "--res-deg", str(args.res_deg),
                "--interp-method", args.interp_method,
                "--dir-work", args.dir_work,
                "--env-script", args.env_script,
            ],
            log_dir / "1_esmf_weights.log",
        )
        step_n += 1
    else:
        print("Pulando etapa de pesos ESMF (--skip-weights ativo)")

    for fhr in (args.fhr1, args.fhr2):
        run_step(
            step_n, total_steps, f"uv -> psi/chi (fhr={fhr})",
            [
                str(SCRIPT_DIR / "3_convert_uv_to_psichi.py"), str(fhr),
                "--idate-start", args.idate_start, "--idate-end", args.idate_end,
                "--mesh-id", args.mesh_id, "--latlon-tag", latlon_tag,
                "--interp-method", args.interp_method,
                "--dir-prev", args.dir_prev,
                "--esmf-weights-dir", args.esmf_weights_dir,
                "--output-dir", args.output_dir,
            ],
            log_dir / f"2_uv2psichi_f{fhr}.log",
        )
        step_n += 1

    for fhr in (args.fhr1, args.fhr2):
        add_variables_args = [
            str(SCRIPT_DIR / "4_add_variables.py"), str(fhr),
            "--idate-start", args.idate_start, "--idate-end", args.idate_end,
            "--dir-prev", args.dir_prev,
            "--output-dir", args.output_dir,
        ]
        if args.with_hydrometeors:
            add_variables_args.append("--with-hydrometeors")
        run_step(
            step_n, total_steps, f"add_variables (fhr={fhr})" +
            (" [+hidrometeoros]" if args.with_hydrometeors else ""),
            add_variables_args,
            log_dir / f"3_add_variables_f{fhr}.log",
        )
        step_n += 1

    run_step(
        step_n, total_steps, f"ncdiff (PTB = FULL_f{args.fhr2} - FULL_f{args.fhr1})",
        [
            str(SCRIPT_DIR / "5_ncdiff.py"),
            "--idate-start", args.idate_start, "--idate-end", args.idate_end,
            "--fhr1", str(args.fhr1), "--fhr2", str(args.fhr2),
            "--output-dir", args.output_dir,
        ],
        log_dir / "4_ncdiff.log",
    )

    print()
    print("=== Pipeline de pre-processamento concluido ===")
    print(f"Logs desta execucao em: {log_dir}")


if __name__ == "__main__":
    main()
