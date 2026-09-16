#!/usr/bin/env python3
"""Porte de 1_run_vbal.bash: prepara o diretorio de treino do VBAL
(namelist/streams do MPAS, YAML do SABER com o bloco BUMP_VerticalBalance)
e submete via PBS o mpasjedi_error_covariance_toolbox.x -- o MOTOR NUMERICO
(regressao vertical do balanco) continua sendo o binario MPAS-JEDI/SABER
real, via MPI; este script so faz a orquestracao (link de arquivos,
geracao de configuracao, submissao do job), exatamente como o bash
original.

MELHORIA DELIBERADA em relacao ao bash: o script original tinha tres
variaveis (DATE_YAML, DATE_FILE, INIT_DATE) que precisavam ser mantidas
consistentes manualmente (havia ate um comentario avisando disso). Aqui
todas sao derivadas de uma UNICA data (--analysis-date), eliminando esse
risco por construcao.

ENV_SCRIPT, DIR_PREV e DIR_GENB NAO sao redefinidos aqui -- ENV_SCRIPT/
DIR_PREV vem de prep/run_prep_pipeline.py (mesma fonte do pre-processamento)
e DIR_GENB vem de 0_link_samples.py (fonte canonica da area de treino, ver
docstring daquele script), para nunca dessincronizar. Mudou o ambiente, onde
ficam as rodadas do MPAS, ou a area do experimento? So precisa editar em um
lugar.

Uso:
    python3 1_run_vbal.py --bg-idate YYYYMMDDHH --analysis-date YYYYMMDDHH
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
from mpas_common import link, prepare_mpas_geometry  # noqa: E402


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
# 0_link_samples.py (ver docstring acima).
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
NMEMBERS = 32
NTASKS = 64
RES = "163842"
SAMPLE_PREFIX = "PTB_f48mf24"

PBS_QUEUE = "pesqextra"
PBS_WALLTIME = "06:00:00"
PBS_JOBNAME = "MPAS_VBAL"

DATE_FMT = "%Y%m%d%H"


def parse_date(s: str) -> datetime:
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2026010200)")


def build_vbal_yaml(date_yaml: str, date_file: str, dir_samples: str, dir_samples_unb: str,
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
        filename: {dir_samples}/{sample_prefix}_%mem%.nc
      pattern: '%mem%'
      nmembers: {nmembers}
      zero padding: 3

  output ensemble:
    filename: {dir_samples_unb}/{sample_prefix}_%{{member}}%.nc
    date: *date
    stream name: control

  saber central block:
    saber block name: ID

  saber outer blocks:
  - saber block name: BUMP_VerticalBalance
    calibration:
      io:
        files prefix: mpas
      drivers:
        write local sampling: true
        write global sampling: true
        compute vertical covariance: true
        compute vertical balance: true
        write vertical balance: true
      sampling:
        computation grid size: 12000
        diagnostic grid size: 200
        reduced levels: 55
        averaging latitude width: 10.0
      vertical balance:
        vbal:
        - balanced variable: velocity_potential
          unbalanced variable: stream_function
          diagonal regression: true
        - balanced variable: temperature
          unbalanced variable: stream_function
        - balanced variable: surface_pressure
          unbalanced variable: stream_function
        pseudo inverse: true
        dominant mode: 20
"""


def build_pbs_script(dir_vbal: str, queue: str, ntasks: int, walltime: str, jobname: str,
                      env_script: str, exedir: str) -> str:
    return f"""#!/bin/bash
#PBS -S /bin/bash
#PBS -q {queue}
#PBS -l select=1:ncpus={ntasks}:mpiprocs={ntasks}
#PBS -l walltime={walltime}
#PBS -N {jobname}
#PBS -j oe
#PBS -o {dir_vbal}/vbal_job.out

source {env_script}
export OMP_NUM_THREADS=1
export GFORTRAN_CONVERT_UNIT='big_endian:101-200'

cd {dir_vbal} || exit 1

mpirun -np {ntasks} {exedir}/mpasjedi_error_covariance_toolbox.x \\
  ./run_vbal.yaml ./run_vbal.runlog

echo "VBAL concluido: $(date)"
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bg-idate", type=parse_date, required=True,
                    help="idate da rodada PREV_MPAS que fornece o background (YYYYMMDDHH)")
    p.add_argument("--analysis-date", type=parse_date, required=True,
                    help="Data/hora do ciclo de treino -- valid time do background, "
                         "data do init.nc e do YAML (YYYYMMDDHH)")
    p.add_argument("--nmembers", type=int, default=None,
                    help="Numero de amostras esperado. Se omitido, detecta automaticamente "
                         "pela contagem real em DIR_SAMPLES (util para experimentar com poucos "
                         "membros); se passado, exige que a contagem bata exatamente.")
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
    dir_samples = dir_proc / "samples"
    dir_samples_unb = dir_proc / "samplesUnbalanced"
    dir_vbal = dir_proc / "VBAL"

    date_yaml = f"{args.analysis_date:%Y-%m-%dT%H:%M:%SZ}"
    date_file = f"{args.analysis_date:%Y-%m-%d_%H}.00.00"
    namelist_date = f"{args.analysis_date:%Y-%m-%d_%H:%M:%S}"
    init_date = f"{args.analysis_date:%Y%m%d%H}"

    bg_file = Path(args.dir_prev) / f"{args.bg_idate:%Y%m%d%H}" / f"mpasout.{args.analysis_date:%Y-%m-%d_%H}.00.00.nc"
    init_file = Path(INIT_DIR) / init_date / f"x1.{args.res}.init.nc"

    nsamp = len(list(dir_samples.glob(f"{args.sample_prefix}_*.nc"))) if dir_samples.is_dir() else 0
    if args.nmembers is None:
        if nsamp == 0:
            sys.exit(f"ERRO: nenhuma amostra encontrada em {dir_samples} (rode 0_link_samples.py antes)")
        args.nmembers = nsamp
        print(f"--nmembers nao informado: detectado automaticamente = {nsamp} amostra(s) em {dir_samples}")
    elif nsamp != args.nmembers:
        sys.exit(f"ERRO: numero de samples ({nsamp}) diferente de --nmembers ({args.nmembers})")

    print("=" * 47)
    print("1) RUN VBAL")
    print("=" * 47)
    for label, val in [
        ("DIR_VBAL", dir_vbal), ("DIR_SAMPLES", dir_samples), ("DIR_SAMPLES_UNB", dir_samples_unb),
        ("NMEMBERS", args.nmembers), ("DATE_FILE", date_file), ("INIT_DATE", init_date),
        ("INIT_FILE", init_file), ("BG_FILE", bg_file), ("DATE_YAML", date_yaml),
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

    # ---- preparacao de diretorios ----
    dir_vbal.mkdir(parents=True, exist_ok=True)
    dir_samples_unb.mkdir(parents=True, exist_ok=True)

    # ---- geometria/namelist/streams MPAS (compartilhado com 2a e seguintes) ----
    prepare_mpas_geometry(
        dir_vbal, invariant_file=Path(INVARIANT_FILE), graph_file=Path(GRAPH_FILE),
        init_file=init_file, bg_file=bg_file, res=args.res, ntasks=args.ntasks,
        date_file=date_file, namelist_date=namelist_date,
        jedi_test_build_dir=Path(JEDI_TEST_BUILD_DIR), physfilesdir=Path(PHYSFILESDIR),
    )

    for i in range(1, args.nmembers + 1):
        tag = f"{i:03d}"
        link(dir_samples / f"{args.sample_prefix}_{tag}.nc", dir_vbal / f"{args.sample_prefix}_{tag}.nc")

    # ---- YAML e PBS ----
    (dir_vbal / "run_vbal.yaml").write_text(
        build_vbal_yaml(date_yaml, date_file, str(dir_samples), str(dir_samples_unb),
                         args.sample_prefix, args.nmembers)
    )
    pbs_path = dir_vbal / "run_vbal.pbs"
    pbs_path.write_text(
        build_pbs_script(str(dir_vbal), args.pbs_queue, args.ntasks, args.pbs_walltime,
                          args.pbs_jobname, args.env_script, EXEDIR)
    )
    pbs_path.chmod(0o755)

    print()
    print("=" * 47)
    print("Diretorio de treino preparado em:", dir_vbal)
    print("=" * 47)

    if args.no_submit:
        print("(--no-submit ativo: PBS nao foi submetido)")
        return

    print("Submetendo VBAL...")
    result = subprocess.run(["qsub", "run_vbal.pbs"], cwd=dir_vbal, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ERRO ao submeter qsub: {result.stderr}")
    jobid = result.stdout.strip()
    (dir_vbal / "job_id_vbal.txt").write_text(jobid + "\n")
    print(f"JOBID = {jobid}")
    print(f"Monitorar: qstat {jobid}")
    print(f"Log: {dir_vbal}/vbal_job.out")
    print(f"Log: {dir_vbal}/run_vbal.runlog")


if __name__ == "__main__":
    main()
