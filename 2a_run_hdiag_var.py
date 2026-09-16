#!/usr/bin/env python3
"""Porte de 2a_run_hdiag_var.bash: prepara o diretorio de treino do
HDIAG_VAR/vargroup1 (namelist/streams do MPAS + YAML do SABER com o bloco
BUMP_NICAS em modo calibracao) e submete via PBS o
mpasjedi_error_covariance_toolbox.x -- mesmo binario do script 1, MOTOR
NUMERICO real via MPI; este script so orquestra (links, YAML, PBS, qsub).

Diagnostica desvio-padrao (mpas.stddev.nc) e comprimentos de correlacao
horizontal/vertical (mpas.cor_rh.nc / mpas.cor_rv.nc) a partir do ensemble
DESBALANCEADO em samplesUnbalanced/ -- por isso depende do script 1 (ou do
1b, se necessario) ja ter rodado. Ver mpas_common.py para o bloco de
geometria/namelist/streams, compartilhado com 1_run_vbal.py.

MELHORIA DELIBERADA (mesma do script 1): DATE_YAML/DATE_FILE/NAMELIST_DATE/
INIT_DATE derivados de uma UNICA data (--analysis-date), eliminando o risco
de inconsistencia manual que o bash original tinha (mesmo comentario de
aviso presente la).

NMEMBERS e dinamico: por padrao conta as amostras de fato presentes em
DIR_SAMPLES_UNB (samplesUnbalanced -- nao samples!), igual ao bash original
via `find | wc -l`; so passa --nmembers se quiser forcar uma checagem exata.

ENV_SCRIPT, DIR_PREV e DIR_GENB NAO sao redefinidos aqui -- mesmas fontes
canonicas de 1_run_vbal.py (prep/run_prep_pipeline.py e 0_link_samples.py).

Uso:
    python3 2a_run_hdiag_var.py --bg-idate YYYYMMDDHH --analysis-date YYYYMMDDHH
"""

import argparse
import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "prep"))
from run_prep_pipeline import ENV_SCRIPT as PREP_ENV_SCRIPT, DIR_PREV as PREP_DIR_PREV  # noqa: E402
from mpas_common import prepare_mpas_geometry  # noqa: E402


def _load_module(name: str, filename: str):
    """Carrega um script local cujo nome comeca com digito (nao e importavel
    com `import` normal -- ver 0_link_samples.py, 3_convert_uv_to_psichi.py etc.)."""
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_link_samples = _load_module("link_samples", "0_link_samples.py")

# ============================================================
# Caminhos fixos do ambiente JACI (iguais ao script bash em producao).
# ENV_SCRIPT/DIR_PREV vem do pre-processamento; DIR_GENB vem de
# 0_link_samples.py (mesmas fontes usadas por 1_run_vbal.py).
# ============================================================
ENV_SCRIPT = PREP_ENV_SCRIPT
DIR_GENB = _link_samples.DIR_GENB
DIR_PREV = PREP_DIR_PREV
BUILDROOT = "/lustre/projetos/satdas/diego_workdir/build-mpich-single"
EXEDIR = f"{BUILDROOT}/bin"
PHYSFILESDIR = f"{BUILDROOT}/_deps/mpas_data-src/atmosphere/physics_wrf/files"
JEDI_TEST_BUILD_DIR = f"{BUILDROOT}/mpas-jedi/test"
GRAPH_FILE = "/lustre/projetos/satdas/diego_workdir/SOURCE/FILE_BASE/invariant/x1.163842.graph.info.part.64"
INVARIANT_FILE = "/lustre/projetos/satdas/diego_workdir/SOURCE/FILE_BASE/invariant/x1.163842.invariant.nc"
INIT_DIR = "/lustre/projetos/satdas/diego_workdir/SOURCE/rodadas/MPAS-A"

# ============================================================
# Parametros do treino (o que muda entre experimentos).
# ============================================================
NTASKS = 64
RES = "163842"
SAMPLE_PREFIX = "PTB_f48mf24"

PBS_QUEUE = "pesqextra"
PBS_WALLTIME = "04:00:00"
PBS_JOBNAME = "MPAS_HDIAG_VAR"

DATE_FMT = "%Y%m%d%H"


def parse_date(s: str) -> datetime:
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2026010200)")


def build_hdiag_yaml(date_yaml: str, date_file: str, dir_samples_unb: str,
                      sample_prefix: str, nmembers: int) -> str:
    return f"""_member config: &memberConfig
  state variables: &vars
  - stream_function
  - velocity_potential
  - temperature
  - spechum
  - surface_pressure
  date: &date '{date_yaml}'
  stream name: control
  transform model to analysis: false

geometry:
  nml_file: "./namelist.atmosphere"
  streams_file: "./streams.atmosphere"
  bump vunit: "avgheight"

background:
  state variables: *vars
  filename: "./bg.{date_file}.nc"
  date: *date
  stream name: control
  transform model to analysis: false

background error:
  covariance model: SABER

  iterative ensemble loading: true

  ensemble:
    members from template:
      template:
        <<: *memberConfig
        filename: {dir_samples_unb}/{sample_prefix}_%iMember%.nc
      pattern: '%iMember%'
      start: 1
      zero padding: 3
      nmembers: {nmembers}

  saber central block:
    saber block name: BUMP_NICAS
    calibration:
      io:
        files prefix: mpas
      drivers:
        compute covariance: true
        compute correlation: true
        multivariate strategy: univariate
        write global sampling: true
        compute variance: true
        compute moments: true
        write diagnostics: true
      sampling:
        computation grid size: 12000
        diagnostic grid size: 1000
        distance classes: 10
        distance class width: 1000.0e3
        reduced levels: 10
        local diagnostic: true
        averaging length-scale: 3000.0e3
      variance:
        objective filtering: true
        filtering iterations: 1
        initial length-scale:
        - variables:
          - stream_function
          - velocity_potential
          - temperature
          - spechum
          - surface_pressure
          value: 3000.0e3
      fit:
        horizontal filtering length-scale: 3000.0e3
      output model files:
      - parameter: stddev
        file:
          filename: ./mpas.stddev.nc
          date: *date
          stream name: control
      - parameter: cor_rh
        file:
          filename: ./mpas.cor_rh.nc
          date: *date
          stream name: control
      - parameter: cor_rv
        file:
          filename: ./mpas.cor_rv.nc
          date: *date
          stream name: control
"""


def build_pbs_script(workdir: str, queue: str, ntasks: int, walltime: str, jobname: str,
                      env_script: str, exedir: str) -> str:
    # NOTA: a linha "mpirun" comentada abaixo existe no bash original (dead
    # code) -- preservada aqui por fidelidade, o job de fato usa mpiexec.
    return f"""#!/bin/bash
#PBS -S /bin/bash
#PBS -q {queue}
#PBS -l select=1:ncpus={ntasks}:mpiprocs={ntasks}
#PBS -l walltime={walltime}
#PBS -N {jobname}
#PBS -j oe
#PBS -o {workdir}/hdiag_job.out

source {env_script}

export OMP_NUM_THREADS=1
export GFORTRAN_CONVERT_UNIT='big_endian:101-200'

cd {workdir} || exit 1

#mpirun -np {ntasks} {exedir}/mpasjedi_error_covariance_toolbox.x ./run_hdiag_var.yaml ./run_hdiag_var.runlog
mpiexec -n {ntasks} {exedir}/mpasjedi_error_covariance_toolbox.x ./run_hdiag_var.yaml ./run_hdiag_var.runlog
echo "HDIAG_VAR concluido: $(date)"
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bg-idate", type=parse_date, required=True,
                    help="MESMO idate/analysis-date usado na chamada de 1_run_vbal.py (YYYYMMDDHH)")
    p.add_argument("--analysis-date", type=parse_date, required=True,
                    help="Data/hora do ciclo de treino -- valid time do background (YYYYMMDDHH)")
    p.add_argument("--nmembers", type=int, default=None,
                    help="Numero de amostras esperado em samplesUnbalanced/. Se omitido, "
                         "detecta automaticamente pela contagem real (igual ao bash original); "
                         "se passado, exige que a contagem bata exatamente.")
    p.add_argument("--ntasks", type=int, default=NTASKS)
    p.add_argument("--res", default=RES)
    p.add_argument("--sample-prefix", default=SAMPLE_PREFIX)
    p.add_argument("--pbs-queue", default=PBS_QUEUE)
    p.add_argument("--pbs-walltime", default=PBS_WALLTIME)
    p.add_argument("--pbs-jobname", default=PBS_JOBNAME)
    p.add_argument("--dir-genb", default=DIR_GENB)
    p.add_argument("--dir-prev", default=DIR_PREV)
    p.add_argument("--env-script", default=ENV_SCRIPT)
    p.add_argument("--no-submit", action="store_true",
                    help="So prepara o diretorio/YAML/PBS, nao roda qsub (para inspecionar antes)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    dir_proc = Path(args.dir_genb) / "proc"
    dir_samples_unb = dir_proc / "samplesUnbalanced"
    dir_hdiag_var = dir_proc / "HDIAG_VAR"
    workdir = dir_hdiag_var / "vargroup1"

    date_yaml = f"{args.analysis_date:%Y-%m-%dT%H:%M:%SZ}"
    date_file = f"{args.analysis_date:%Y-%m-%d_%H}.00.00"
    namelist_date = f"{args.analysis_date:%Y-%m-%d_%H:%M:%S}"
    init_date = f"{args.analysis_date:%Y%m%d%H}"

    bg_file = Path(args.dir_prev) / f"{args.bg_idate:%Y%m%d%H}" / f"mpasout.{args.analysis_date:%Y-%m-%d_%H}.00.00.nc"
    init_file = Path(INIT_DIR) / init_date / f"x1.{args.res}.init.nc"

    nsamp = len(list(dir_samples_unb.glob(f"{args.sample_prefix}_*.nc"))) if dir_samples_unb.is_dir() else 0
    if args.nmembers is None:
        args.nmembers = nsamp
        print(f"--nmembers nao informado: detectado automaticamente = {nsamp} amostra(s) em {dir_samples_unb}")
    elif nsamp != args.nmembers:
        sys.exit(f"ERRO: numero de samples ({nsamp}) diferente de --nmembers ({args.nmembers})")

    print("=" * 47)
    print("2a) RUN HDIAG_VAR -- vargroup1")
    print("=" * 47)
    for label, val in [
        ("WORKDIR", workdir), ("DIR_SAMPLES_UNB", dir_samples_unb), ("NMEMBERS", args.nmembers),
        ("DATE_FILE", date_file), ("INIT_DATE", init_date), ("INIT_FILE", init_file),
        ("BG_FILE", bg_file), ("DATE_YAML", date_yaml),
    ]:
        print(f"{label:16s}= {val}")
    print()

    # ---- checagens ----
    required = [
        Path(EXEDIR) / "mpasjedi_error_covariance_toolbox.x",
        Path(GRAPH_FILE), Path(INVARIANT_FILE), init_file, bg_file,
    ]
    for f in required:
        if not f.exists():
            sys.exit(f"ERRO: arquivo nao encontrado: {f}")

    if args.nmembers < 2:
        sys.exit(f"ERRO: poucos membros em {dir_samples_unb} (NMEMBERS={args.nmembers})\n"
                  f"Execute 1_run_vbal.py (ou 1b_run_vbal_apply.py) antes deste.")

    # ---- preparacao de diretorio + geometria/namelist/streams MPAS ----
    workdir.mkdir(parents=True, exist_ok=True)
    prepare_mpas_geometry(
        workdir, invariant_file=Path(INVARIANT_FILE), graph_file=Path(GRAPH_FILE),
        init_file=init_file, bg_file=bg_file, res=args.res, ntasks=args.ntasks,
        date_file=date_file, namelist_date=namelist_date,
        jedi_test_build_dir=Path(JEDI_TEST_BUILD_DIR), physfilesdir=Path(PHYSFILESDIR),
    )

    # ---- YAML e PBS ----
    (workdir / "run_hdiag_var.yaml").write_text(
        build_hdiag_yaml(date_yaml, date_file, str(dir_samples_unb), args.sample_prefix, args.nmembers)
    )
    pbs_path = workdir / "run_hdiag_var.pbs"
    pbs_path.write_text(
        build_pbs_script(str(workdir), args.pbs_queue, args.ntasks, args.pbs_walltime,
                          args.pbs_jobname, args.env_script, EXEDIR)
    )
    pbs_path.chmod(0o755)

    print()
    print("=" * 47)
    print("Diretorio de treino preparado em:", workdir)
    print("=" * 47)

    if args.no_submit:
        print("(--no-submit ativo: PBS nao foi submetido)")
        return

    print("Submetendo HDIAG_VAR vargroup1...")
    result = subprocess.run(["qsub", "run_hdiag_var.pbs"], cwd=workdir, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ERRO ao submeter qsub: {result.stderr}")
    jobid = result.stdout.strip()
    (workdir / "job_id.txt").write_text(jobid + "\n")
    print(f"JOBID = {jobid}")
    print()
    print("Saidas esperadas:")
    print(f"  {workdir}/mpas.stddev.nc")
    print(f"  {workdir}/mpas.cor_rh.nc")
    print(f"  {workdir}/mpas.cor_rv.nc")
    print()
    print(f"Monitorar: qstat {jobid}")
    print(f"Log: {workdir}/hdiag_job.out")
    print(f"Log: {workdir}/run_hdiag_var.runlog")


if __name__ == "__main__":
    main()
