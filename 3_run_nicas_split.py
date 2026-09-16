#!/usr/bin/env python3
"""Porte de 3_run_nicas_split.bash: calibra o NICAS (localizacao/BUMP_NICAS)
separadamente para cada variavel do grupo 1 (e, se --include-hydrometeors,
tambem para cada hidrometeoro), a partir dos comprimentos de correlacao
mesclados em HDIAG_VAR/merge/ (saida do 2c). Mesmo motor numerico
(mpasjedi_error_covariance_toolbox.x via MPI); este script so orquestra --
gera um subdiretorio, namelist/streams/YAML/PBS proprios e submete um job
PBS por variavel (rodam em paralelo, independentes entre si).

HIDROMETEOROS: a versao de producao (GEN_B/3_run_nicas_split.bash) so
processa as 5 variaveis do grupo 1 (LIST_VARS sem qc/qi/qr/qs/qg). Uma
versao mais antiga do mesmo script (achada na pasta de rascunhos do Diego,
C:/Users/diego/Documents/runGenB/GB/proc/), de um cluster SLURM anterior,
incluia os hidrometeoros na mesma lista -- confirma que, quando a matriz B
esta sendo treinada COM hidrometeoros, o NICAS tambem precisa ser calibrado
para cada um deles, exatamente como para as outras variaveis. Aqui isso
vira --include-hydrometeors (mesmo nome/padrao usado em 2c), que ESTENDE a
lista de variaveis processadas -- nao precisa de nenhum caminho de codigo
separado, e sao apenas mais variaveis no mesmo loop. Antes de rodar, o
script CONFERE que os arquivos mesclados (HDIAG_VAR/merge/mpas.cor_rh.nc e
cor_rv.nc) realmente contem os hidrometeoros -- ou seja, que 2c rodou com
--include-hydrometeors tambem -- e para com erro claro se nao.

nc1max e a resolucao do NICAS sao parametros empiricos de sintonia (o
script SLURM antigo usava valores bem maiores, provavelmente calibrados
para outra resolucao/dominio) -- aqui ficam como CLI overridaveis, com os
mesmos defaults da versao de producao atual.

MELHORIA DELIBERADA (mesma dos scripts 1/2a): DATE_YAML/DATE_FILE/
NAMELIST_DATE/INIT_DATE derivados de uma UNICA data (--analysis-date).

ENV_SCRIPT/DIR_PREV vem de prep/run_prep_pipeline.py; DIR_GENB vem de
0_link_samples.py -- mesmas fontes canonicas dos demais scripts de treino.

Uso:
    python3 3_run_nicas_split.py --bg-idate YYYYMMDDHH --analysis-date YYYYMMDDHH
    python3 3_run_nicas_split.py --bg-idate YYYYMMDDHH --analysis-date YYYYMMDDHH --include-hydrometeors
"""

import argparse
import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import netCDF4

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "prep"))
from run_prep_pipeline import ENV_SCRIPT as PREP_ENV_SCRIPT, DIR_PREV as PREP_DIR_PREV  # noqa: E402
from mpas_common import link, prepare_mpas_geometry  # noqa: E402


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_link_samples = _load_module("link_samples", "0_link_samples.py")

# ============================================================
# Caminhos fixos do ambiente JACI (iguais ao script bash em producao).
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
CORE_VARS = ["stream_function", "velocity_potential", "temperature", "spechum", "surface_pressure"]
HYDROMETEOR_VARS = ["qc", "qi", "qr", "qs", "qg"]

NC1MAX_CORE = 15000
NC1MAX_HYDRO = 30000
NICAS_RESOLUTION = 8
VERT_LEVEL_DEFAULT = 36
VERT_LEVEL_SURFACE_PRESSURE = 1

PBS_QUEUE = "pesqextra"
PBS_WALLTIME = "04:00:00"

DATE_FMT = "%Y%m%d%H"

DIRAC_POINTS = [
    (-45.0, 0.0), (-135.0, 0.0), (45.0, 0.0), (135.0, 0.0),
    (-135.0, 45.0), (-45.0, 45.0), (45.0, 45.0), (135.0, 45.0),
    (-135.0, -45.0), (-45.0, -45.0), (45.0, -45.0), (135.0, -45.0),
]


def parse_date(s: str) -> datetime:
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2026010200)")


def has_vars(ncfile: Path, varnames) -> list:
    with netCDF4.Dataset(ncfile, "r") as ds:
        return [v for v in varnames if v not in ds.variables]


def build_nicas_yaml(variable: str, date_yaml: str, date_file: str, nc1max: int,
                      nicas_resolution: int, vert_level_dirac: int) -> str:
    dirac_block = "\n".join(
        f"""      - longitude: {lon}
        latitude: {lat}
        level: {vert_level_dirac}
        variable: {variable}"""
        for lon, lat in DIRAC_POINTS
    )
    return f"""geometry:
  nml_file: "./namelist.atmosphere"
  streams_file: "./streams.atmosphere"
  deallocate non-da fields: true
  bump vunit: "avgheight"

background:
  state variables: &vars
  - {variable}
  filename: "./bg.{date_file}.nc"
  date: &date '{date_yaml}'
  stream name: control
  transform model to analysis: false

background error:
  covariance model: SABER

  saber central block:
    saber block name: BUMP_NICAS
    calibration:
      io:
        files prefix: mpas
      drivers:
        multivariate strategy: univariate
        compute nicas: true
        write local nicas: true
        write global nicas: true
        write nicas grids: true
        internal dirac test: true
      nicas:
        resolution: {nicas_resolution}
        max horizontal grid size: {nc1max}
      dirac:
{dirac_block}
      input model files:
      - parameter: rh
        file:
          filename: ../mpas.cor_rh.nc
          date: *date
          stream name: control
      - parameter: rv
        file:
          filename: ../mpas.cor_rv.nc
          date: *date
          stream name: control
      output model files:
      - parameter: nicas_norm
        file:
          filename: ./mpas.nicas_norm.nc
          date: *date
          stream name: control
      - parameter: dirac_nicas
        file:
          filename: ./mpas.dirac_nicas.nc
          date: *date
          stream name: control
"""


def build_pbs_script(workdir_var: str, variable: str, queue: str, ntasks: int, walltime: str,
                      env_script: str, exedir: str) -> str:
    return f"""#!/bin/bash
#PBS -S /bin/bash
#PBS -q {queue}
#PBS -l select=1:ncpus={ntasks}:mpiprocs={ntasks}
#PBS -l walltime={walltime}
#PBS -N NICAS_{variable}
#PBS -j oe
#PBS -o {workdir_var}/nicas_job.out

#source /lustre/projetos/satdas/opt/spack/linux-sles15-zen4/gcc-13.3.0/lmod-8.7.37-6uohtfnul3kvi74dn5y2gj4dkj2hd77p/lmod/lmod/init/bash
#source /lustre/projetos/satdas/diego_workdir/spack_env_for_mpas_bundle/gcc13.3-openmpi.sh

export OMP_NUM_THREADS=1
export GFORTRAN_CONVERT_UNIT='big_endian:101-200'

source {env_script}

cd {workdir_var} || exit 1

#mpirun -np {ntasks} {exedir}/mpasjedi_error_covariance_toolbox.x  ./run_nicas.yaml ./run_nicas.runlog
mpiexec -n {ntasks} {exedir}/mpasjedi_error_covariance_toolbox.x ./run_nicas.yaml ./run_nicas.runlog

echo "NICAS {variable} concluido: $(date)"
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bg-idate", type=parse_date, required=True,
                    help="MESMO idate usado nos scripts 1/2a/2b para este experimento (YYYYMMDDHH)")
    p.add_argument("--analysis-date", type=parse_date, required=True,
                    help="Data/hora do ciclo de treino -- valid time do background (YYYYMMDDHH)")
    p.add_argument("--include-hydrometeors", action="store_true",
                    help="Tambem calibra NICAS para qc/qi/qr/qs/qg -- exige que "
                         "2c_modify_diagnostics.py tenha rodado com --include-hydrometeors.")
    p.add_argument("--nc1max-core", type=int, default=NC1MAX_CORE)
    p.add_argument("--nc1max-hydro", type=int, default=NC1MAX_HYDRO)
    p.add_argument("--nicas-resolution", type=int, default=NICAS_RESOLUTION)
    p.add_argument("--vert-level-default", type=int, default=VERT_LEVEL_DEFAULT)
    p.add_argument("--ntasks", type=int, default=NTASKS)
    p.add_argument("--res", default=RES)
    p.add_argument("--pbs-queue", default=PBS_QUEUE)
    p.add_argument("--pbs-walltime", default=PBS_WALLTIME)
    p.add_argument("--dir-genb", default=DIR_GENB)
    p.add_argument("--dir-prev", default=DIR_PREV)
    p.add_argument("--env-script", default=ENV_SCRIPT)
    p.add_argument("--no-submit", action="store_true",
                    help="So prepara os diretorios/YAML/PBS, nao roda qsub (para inspecionar antes)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    dir_proc = Path(args.dir_genb) / "proc"
    nicas_dir = dir_proc / "NICAS.split"
    merge_dir = dir_proc / "HDIAG_VAR" / "merge"
    workdir = nicas_dir

    date_yaml = f"{args.analysis_date:%Y-%m-%dT%H:%M:%SZ}"
    date_file = f"{args.analysis_date:%Y-%m-%d_%H}.00.00"
    namelist_date = f"{args.analysis_date:%Y-%m-%d_%H:%M:%S}"
    init_date = f"{args.analysis_date:%Y%m%d%H}"

    bg_file = Path(args.dir_prev) / f"{args.bg_idate:%Y%m%d%H}" / f"mpasout.{args.analysis_date:%Y-%m-%d_%H}.00.00.nc"
    init_file = Path(INIT_DIR) / init_date / f"x1.{args.res}.init.nc"
    cor_rh = merge_dir / "mpas.cor_rh.nc"
    cor_rv = merge_dir / "mpas.cor_rv.nc"

    list_vars = list(CORE_VARS)
    if args.include_hydrometeors:
        list_vars += HYDROMETEOR_VARS

    print("=" * 47)
    print("3) RUN NICAS SPLIT")
    print("=" * 47)
    for label, val in [
        ("WORKDIR", workdir), ("MERGE_DIR", merge_dir), ("LIST_VARS", " ".join(list_vars)),
        ("DATE_FILE", date_file), ("INIT_FILE", init_file), ("BG_FILE", bg_file),
    ]:
        print(f"{label:16s}= {val}")
    print()

    # ---- checagens ----
    required = [
        Path(EXEDIR) / "mpasjedi_error_covariance_toolbox.x",
        Path(GRAPH_FILE), Path(INVARIANT_FILE), init_file, bg_file, cor_rh, cor_rv,
    ]
    for f in required:
        if not f.exists():
            sys.exit(f"ERRO: arquivo nao encontrado: {f}\n"
                      f"Execute os scripts anteriores (1, 2a, 2c) antes deste.")

    if args.include_hydrometeors:
        missing_rh = has_vars(cor_rh, HYDROMETEOR_VARS)
        missing_rv = has_vars(cor_rv, HYDROMETEOR_VARS)
        if missing_rh or missing_rv:
            sys.exit(
                "ERRO: --include-hydrometeors ligado, mas os arquivos mesclados nao tem "
                "os hidrometeoros.\n"
                f"  Faltando em {cor_rh}: {missing_rh}\n"
                f"  Faltando em {cor_rv}: {missing_rv}\n"
                "Rode 2c_modify_diagnostics.py --include-hydrometeors antes deste script."
            )

    workdir.mkdir(parents=True, exist_ok=True)
    link(cor_rh, workdir / "mpas.cor_rh.nc")
    link(cor_rv, workdir / "mpas.cor_rv.nc")

    jobids = {}
    for variable in list_vars:
        print("-" * 47)
        print(f"Processing NICAS for {variable}")
        print("-" * 47)

        workdir_var = workdir / variable
        workdir_var.mkdir(parents=True, exist_ok=True)

        prepare_mpas_geometry(
            workdir_var, invariant_file=Path(INVARIANT_FILE), graph_file=Path(GRAPH_FILE),
            init_file=init_file, bg_file=bg_file, res=args.res, ntasks=args.ntasks,
            date_file=date_file, namelist_date=namelist_date,
            jedi_test_build_dir=Path(JEDI_TEST_BUILD_DIR), physfilesdir=Path(PHYSFILESDIR),
            stream_list_content=variable + "\n", link_test_build_stream_lists=False,
        )

        nc1max = args.nc1max_hydro if variable in HYDROMETEOR_VARS else args.nc1max_core
        vert_level_dirac = VERT_LEVEL_SURFACE_PRESSURE if variable == "surface_pressure" else args.vert_level_default

        (workdir_var / "run_nicas.yaml").write_text(
            build_nicas_yaml(variable, date_yaml, date_file, nc1max, args.nicas_resolution, vert_level_dirac)
        )
        pbs_path = workdir_var / "run_nicas.pbs"
        pbs_path.write_text(
            build_pbs_script(str(workdir_var), variable, args.pbs_queue, args.ntasks,
                              args.pbs_walltime, args.env_script, EXEDIR)
        )
        pbs_path.chmod(0o755)

        if args.no_submit:
            print(f"(--no-submit ativo: PBS de {variable} nao foi submetido)")
            print()
            continue

        result = subprocess.run(["qsub", "run_nicas.pbs"], cwd=workdir_var, capture_output=True, text=True)
        if result.returncode != 0:
            sys.exit(f"ERRO ao submeter qsub para {variable}: {result.stderr}")
        jobid = result.stdout.strip()
        (workdir_var / "job_id.txt").write_text(jobid + "\n")
        jobids[variable] = jobid
        print(f"Job submetido para {variable}: {jobid}")
        print()

    print("=" * 47)
    if args.no_submit:
        print("3) NICAS SPLIT PREPARADO (--no-submit ativo)")
    else:
        print("3) NICAS SPLIT SUBMETIDO -- aguardando jobs")
        for variable, jobid in jobids.items():
            print(f"  {variable:20s} {jobid}")
    print("=" * 47)
    print("Monitorar: qstat")


if __name__ == "__main__":
    main()
