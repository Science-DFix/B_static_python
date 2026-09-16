#!/usr/bin/env python3
"""Porte de 6_dirac.bash: teste Dirac -- roda o
mpasjedi_error_covariance_toolbox.x em modo LEITURA (nao calibracao) sobre
a B ja calibrada (VBAL + HDIAG/stddev + NICAS), aplicando um impulso
(delta de Dirac) numa unica variavel/nivel/ponto e escrevendo a resposta
espacial completa da B em mpas.dirac.nc -- o diagnostico mais direto para
"olhar dentro" da B calibrada (comprimentos de correlacao, propagacao
entre variaveis via BUMP_VerticalBalance, etc).

MOTOR NUMERICO: mesmo binario do script 1/2a (mpasjedi_error_covariance_
toolbox.x), so que em modo leitura em vez de calibracao -- nao
reimplementado, este script so orquestra.

Igual ao 5_SO.bash, a versao de producao (GEN_B/6_dirac.bash) ja e a mais
madura; a versao na pasta de rascunhos do Diego e um draft SLURM antigo
sem qualquer mencao a hidrometeoros (nao aplicavel aqui).

*** INCONSISTENCIA ENCONTRADA NO BASH ORIGINAL, RESOLVIDA AQUI ***: a lista
de arquivos obrigatorios do bash conferia um nome fixo
"mpas_nicas_local_000128-000001.nc" e "mpas_vbal_local_000128-000001.nc"
(128 ranks hardcoded) -- mas o DEFAULT de --ntasks em 1_run_vbal.py e
3_run_nicas_split.py e 64, nao 128, entao rodando esses dois com o
default os arquivos saem com pad "000064-*" e o bash NUNCA acharia esses
arquivos. Em vez de escolher um numero fixo (que quebraria de novo assim
que a rodada usasse outro numero de ranks -- 32/64/128/512/...), BUMP_NP e
DETECTADO AUTOMATICAMENTE a partir dos nomes reais dos arquivos locais ja
presentes em DIR_VBAL/DIR_NICAS_MERGE (ver mpas_common.detect_bump_pad).
Isso torna o numero de ranks usado na calibracao (1/3) e neste script
sempre consistentes por construcao, sem precisar editar nada quando ele
mudar. --bump-np so existe para FORCAR um valor se precisar.

Parametros do impulso (variavel/nivel/lat/lon) sao decisoes de
EXPERIMENTO -- todos CLI overridaveis. O comentario do bash original
("ponto unico para evitar 'duplicated dirac on >1 processors'") foi
preservado -- e uma restricao real do SABER/BUMP_NICAS ao testar Dirac em
paralelo, nao um capricho.

DIR_GENB vem de 0_link_samples.py -- mesma fonte canonica dos demais
scripts de treino.

Uso:
    python3 6_dirac.py --bg-idate YYYYMMDDHH --analysis-date YYYYMMDDHH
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


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_link_samples = _load_module("link_samples", "0_link_samples.py")
from mpas_common import detect_bump_pad  # noqa: E402

# ============================================================
# Caminhos fixos do ambiente JACI (iguais ao script bash em producao).
# ============================================================
ENV_SCRIPT = PREP_ENV_SCRIPT
DIR_GENB = _link_samples.DIR_GENB
DIR_PREV = PREP_DIR_PREV
BUILDROOT = "/lustre/projetos/satdas/diego_workdir/build-mpich-single"
EXEDIR = f"{BUILDROOT}/bin"
PHYSFILESDIR = f"{BUILDROOT}/_deps/mpas_data-src/atmosphere/physics_wrf/files"
# NOTA: "invariant/" (nao "60km/" como em 2b/5) -- fiel ao bash original.
GRAPH_FILE = "/lustre/projetos/satdas/diego_workdir/SOURCE/FILE_BASE/invariant/x1.163842.graph.info.part.128"
INVARIANT_FILE = "/lustre/projetos/satdas/diego_workdir/SOURCE/FILE_BASE/invariant/x1.163842.invariant.nc"
INIT_DIR = "/lustre/projetos/satdas/diego_workdir/SOURCE/rodadas/MPAS-A"

RES = "163842"
NTASKS = 128

PBS_QUEUE = "pesqextra"
PBS_WALLTIME = "02:00:00"
PBS_JOBNAME = "MPAS_DIRAC"

# Defaults do teste Dirac (bash original).
DIRAC_VAR = "temperature"
DIRAC_LEVEL = 10
DIRAC_LAT = "30.31011691"
DIRAC_LON = "130.11182691"

DATE_FMT = "%Y%m%d%H"

PHYSICS_TABLE_FILES = [
    "GENPARM.TBL", "LANDUSE.TBL", "SOILPARM.TBL", "VEGPARM.TBL",
    "COMPATIBILITY", "VERSION", "CAM_ABS_DATA.DBL", "CAM_AEROPT_DATA.DBL",
    "OZONE_DAT.TBL", "OZONE_LAT.TBL", "OZONE_PLEV.TBL",
    "RRTMG_LW_DATA", "RRTMG_LW_DATA.DBL", "RRTMG_SW_DATA", "RRTMG_SW_DATA.DBL",
]

GEOVARS_YAML = """fields:
  - field name: air_pressure
    mpas template field: theta
    mpas identity field: pressure

  - field name: air_pressure_levels
    mpas template field: w

  - field name: upward_air_velocity
    mpas template field: theta

  - field name: geopotential_height
    mpas template field: theta

  - field name: geopotential_height_levels
    mpas template field: w

  - field name: virtual_temperature
    mpas template field: theta

  - field name: air_temperature
    mpas template field: theta
    mpas identity field: temperature

  - field name: temperature
    mpas template field: theta
    mpas identity field: temperature

  - field name: eastward_wind
    mpas template field: theta
    mpas identity field: uReconstructZonal

  - field name: northward_wind
    mpas template field: theta
    mpas identity field: uReconstructMeridional

  - field name: specific_humidity
    mpas template field: theta
    mpas identity field: spechum

  - field name: surface_pressure
    mpas template field: u10
    mpas identity field: surface_pressure

  - field name: landmask
    mpas template field: ivgtyp
    mpas identity field: landmask

  - field name: seaice_fraction
    mpas template field: u10
    mpas identity field: xice

  - field name: skin_temperature
    mpas template field: u10
    mpas identity field: skintemp

  - field name: uwind_at_10m
    mpas template field: u10
    mpas identity field: u10

  - field name: vwind_at_10m
    mpas template field: u10
    mpas identity field: v10

  - field name: qv
    mpas template field: theta
    mpas identity field: qv

  - field name: qc
    mpas template field: theta
    mpas identity field: qc

  - field name: qi
    mpas template field: theta
    mpas identity field: qi

  - field name: qr
    mpas template field: theta
    mpas identity field: qr

  - field name: qs
    mpas template field: theta
    mpas identity field: qs

  - field name: qg
    mpas template field: theta
    mpas identity field: qg
"""

KEPTVARS_YAML = """fields:
  - re_cloud
  - re_ice
  - re_snow
  - cldfrac
  - lai
  - u10
  - v10
  - q2
  - t2m
  - pressure_p
  - pressure
  - pressure_base
  - surface_pressure
  - rho
  - theta
  - temperature
  - relhum
  - spechum
  - u
  - uReconstructZonal
  - uReconstructMeridional
  - stream_function
  - velocity_potential
  - landmask
  - xice
  - snowc
  - znt
  - skintemp
  - ivgtyp
  - isltyp
  - snowh
  - vegfra
  - smois
  - tslb
  - vorticity
  - w
"""

# NOTA: diferente do stream_list.atmosphere.background de 5_SO.py --
# aqui NAO tem ivgtyp/isltyp/landmask/znt/t2m. Fiel ao bash original.
STREAM_LIST_BACKGROUND = """cldfrac
lai
pressure_base
pressure_p
re_cloud
re_ice
re_snow
rho
scalars
skintemp
smois
snowc
snowh
surface_pressure
theta
tslb
u
u10
uReconstructZonal
uReconstructMeridional
v10
vegfra
w
xice
"""

STREAM_LIST_CONTROL = """scalars
spechum
stream_function
surface_pressure
temperature
uReconstructZonal
uReconstructMeridional
velocity_potential
"""

STREAM_LIST_ANALYSIS = """pressure_p
rho
scalars
surface_pressure
theta
u
uReconstructZonal
uReconstructMeridional
"""

STREAM_LIST_ENSEMBLE = """pressure_base
pressure_p
scalars
surface_pressure
theta
uReconstructZonal
uReconstructMeridional
"""


def parse_date(s: str) -> datetime:
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2026010200)")


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def build_namelist(res: str, namelist_date: str) -> str:
    return f"""&nhyd_model
    config_dt = 360
    config_start_time = '{namelist_date}'
    config_run_duration = '0_06:00:00'
    config_split_dynamics_transport = true
    config_number_of_sub_steps = 2
    config_dynamics_split_steps = 3
    config_h_mom_eddy_visc2 = 0.0
    config_h_mom_eddy_visc4 = 0.0
    config_v_mom_eddy_visc2 = 0.0
    config_h_theta_eddy_visc2 = 0.0
    config_h_theta_eddy_visc4 = 0.0
    config_v_theta_eddy_visc2 = 0.0
    config_horiz_mixing = '2d_smagorinsky'
    config_len_disp = 60000.0
    config_visc4_2dsmag = 0.05
    config_w_adv_order = 3
    config_theta_adv_order = 3
    config_scalar_adv_order = 3
    config_u_vadv_order = 3
    config_w_vadv_order = 3
    config_theta_vadv_order = 3
    config_scalar_vadv_order = 3
    config_scalar_advection = true
    config_positive_definite = false
    config_monotonic = true
    config_coef_3rd_order = 0.25
    config_epssm = 0.1
    config_smdiv = 0.1
/
&damping
    config_zd = 22000.0
    config_xnutr = 0.2
/
&io
    config_pio_num_iotasks = 0
    config_pio_stride = 1
/
&decomposition
    config_block_decomp_file_prefix = 'x1.{res}.graph.info.part.'
/
&physics
    config_sst_update = false
    config_sstdiurn_update = false
    config_deepsoiltemp_update = false
    config_radtlw_interval = 'none'
    config_radtsw_interval = 'none'
    config_o3climatology = false
    config_bucket_update = 'none'
    config_physics_suite = 'none'
/
&assimilation
    config_jedi_da = true
/
"""


def build_streams(res: str) -> str:
    return f"""<streams>

<immutable_stream name="invariant"
                  type="input"
                  precision="single"
                  filename_template="x1.{res}.invariant.nc"
                  io_type="pnetcdf,cdf5"
                  input_interval="initial_only" />

<immutable_stream name="input"
                  type="input"
                  precision="single"
                  filename_template="templateFields.{res}.nc"
                  io_type="pnetcdf,cdf5"
                  input_interval="initial_only" />

<immutable_stream name="da_state"
                  type="output"
                  precision="single"
                  io_type="pnetcdf,cdf5"
                  filename_template="mpasout.$Y-$M-$D_$h.$m.$s.nc"
                  output_interval="none"
                  clobber_mode="overwrite" />

<stream name="background"
        type="input;output"
        precision="single"
        io_type="pnetcdf,cdf5"
        filename_template="background.nc"
        input_interval="none"
        output_interval="none"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.background"/>
</stream>

<stream name="analysis"
        type="output"
        precision="single"
        io_type="pnetcdf,cdf5"
        filename_template="analysis.nc"
        output_interval="none"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.analysis"/>
</stream>

<stream name="ensemble"
        type="input;output"
        precision="single"
        io_type="pnetcdf,cdf5"
        filename_template="ensemble.nc"
        input_interval="none"
        output_interval="none"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.ensemble"/>
</stream>

<stream name="control"
        type="input;output"
        precision="single"
        io_type="pnetcdf,cdf5"
        filename_template="control.nc"
        input_interval="none"
        output_interval="none"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.control"/>
</stream>

<stream name="output"
        type="none"
        filename_template="output.nc"
        output_interval="0_01:00:00" >
</stream>

<stream name="diagnostics"
        type="none"
        filename_template="diagnostics.nc"
        output_interval="0_01:00:00" >
</stream>

</streams>
"""


def build_dirac_yaml(date_yaml: str, dir_nicas_merge: str, stddev_file: str, dir_vbal: str,
                      dirac_var: str, dirac_level: int, dirac_lat: str, dirac_lon: str) -> str:
    return f"""geometry:
  nml_file: "./namelist.atmosphere"
  streams_file: "./streams.atmosphere"
  deallocate non-da fields: false

background:
  state variables: &statevars
  - spechum
  - surface_pressure
  - temperature
  - uReconstructMeridional
  - uReconstructZonal
  - theta
  - rho
  - u
  - qv
  - pressure
  - pressure_p
  filename: "./background.nc"
  date: &date '{date_yaml}'

background error:
  covariance model: SABER

  saber central block:
    saber block name: BUMP_NICAS
    active variables: &ctlvars
    - stream_function
    - velocity_potential
    - temperature
    - spechum
    - surface_pressure
    read:
      io:
        data directory: {dir_nicas_merge}
        files prefix: mpas
      drivers:
        multivariate strategy: univariate
        read local nicas: true
      grids:
      - model:
          variables:
          - stream_function
          - velocity_potential
          - temperature
          - spechum
      - model:
          variables:
          - surface_pressure

  saber outer blocks:
  - saber block name: StdDev
    read:
      model file:
        filename: {stddev_file}
        date: *date
        stream name: control

  - saber block name: BUMP_VerticalBalance
    read:
      io:
        data directory: {dir_vbal}
        files prefix: mpas
      drivers:
        read local sampling: true
        read vertical balance: true
      vertical balance:
        vbal:
        - balanced variable: velocity_potential
          unbalanced variable: stream_function
          diagonal regression: true
        - balanced variable: temperature
          unbalanced variable: stream_function
        - balanced variable: surface_pressure
          unbalanced variable: stream_function

  linear variable change:
    linear variable change name: Control2Analysis
    input variables: *ctlvars
    output variables: [spechum,surface_pressure,temperature,uReconstructMeridional,uReconstructZonal]

dirac:
  ndir: 1
  dirLats: [{dirac_lat}]
  dirLons: [{dirac_lon}]
  ildir: {dirac_level}
  dirvar: {dirac_var}

output dirac:
  filename: "./mpas.dirac.nc"
  date: *date
  stream name: control
"""


def build_pbs_script(workdir: str, queue: str, ntasks: int, walltime: str, jobname: str, exedir: str) -> str:
    return f"""#!/bin/bash
#PBS -S /bin/bash
#PBS -q {queue}
#PBS -l select=1:ncpus={ntasks}:mpiprocs={ntasks}
#PBS -l walltime={walltime}
#PBS -N {jobname}
#PBS -j oe
#PBS -o {workdir}/dirac_job.out

source /lustre/projetos/satdas/opt/spack/linux-sles15-zen4/gcc-13.3.0/lmod-8.7.37-6uohtfnul3kvi74dn5y2gj4dkj2hd77p/lmod/lmod/init/bash
source /lustre/projetos/satdas/diego_workdir/spack_env_for_mpas_bundle/gcc13.3-openmpi.sh

export OMP_NUM_THREADS=1
export GFORTRAN_CONVERT_UNIT='big_endian:101-200'
ulimit -s unlimited

cd {workdir} || exit 1

mpirun -np {ntasks} {exedir}/mpasjedi_error_covariance_toolbox.x \\
  ./run_dirac.yaml ./run_dirac.runlog

echo "DIRAC concluido: $(date)"
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bg-idate", type=parse_date, required=True,
                    help="idate da rodada PREV_MPAS que fornece o background (YYYYMMDDHH)")
    p.add_argument("--analysis-date", type=parse_date, required=True,
                    help="Data/hora do ciclo -- valid time do background, data do init.nc (YYYYMMDDHH)")
    p.add_argument("--dirac-var", default=DIRAC_VAR)
    p.add_argument("--dirac-level", type=int, default=DIRAC_LEVEL)
    p.add_argument("--dirac-lat", default=DIRAC_LAT)
    p.add_argument("--dirac-lon", default=DIRAC_LON)
    p.add_argument("--ntasks", type=int, default=NTASKS)
    p.add_argument("--bump-np", type=int, default=None,
                    help="Numero de ranks dos arquivos locais VBAL/NICAS. Se omitido, "
                         "DETECTADO AUTOMATICAMENTE a partir dos arquivos ja presentes em "
                         "DIR_VBAL/DIR_NICAS_MERGE -- so passe para forcar um valor.")
    p.add_argument("--res", default=RES)
    p.add_argument("--pbs-queue", default=PBS_QUEUE)
    p.add_argument("--pbs-walltime", default=PBS_WALLTIME)
    p.add_argument("--pbs-jobname", default=PBS_JOBNAME)
    p.add_argument("--dir-genb", default=DIR_GENB)
    p.add_argument("--dir-prev", default=DIR_PREV)
    p.add_argument("--no-submit", action="store_true",
                    help="So prepara o diretorio/YAML/PBS, nao roda qsub (para inspecionar antes)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    dir_proc = Path(args.dir_genb) / "proc"
    dir_nicas_merge = dir_proc / "NICAS.split" / "merge"
    stddev_file = dir_proc / "HDIAG_VAR" / "merge" / "mpas.stddev.nc"
    dir_vbal = dir_proc / "VBAL"
    workdir = dir_proc / "Dirac" / f"test_{args.dirac_var}"

    date_yaml = f"{args.analysis_date:%Y-%m-%dT%H:%M:%SZ}"
    date_file = f"{args.analysis_date:%Y-%m-%d_%H}.00.00"
    namelist_date = f"{args.analysis_date:%Y-%m-%d_%H:%M:%S}"
    init_date = f"{args.analysis_date:%Y%m%d%H}"

    bg_file = Path(args.dir_prev) / f"{args.bg_idate:%Y%m%d%H}" / f"mpasout.{date_file}.nc"
    init_file = Path(INIT_DIR) / init_date / f"x1.{args.res}.init.nc"

    print("=" * 47)
    print("6) RUN DIRAC")
    print("=" * 47)
    for label, val in [
        ("WORKDIR", workdir), ("DIR_NICAS_MERGE", dir_nicas_merge), ("STDDEV_FILE", stddev_file),
        ("DIR_VBAL", dir_vbal), ("DATE_FILE", date_file), ("INIT_FILE", init_file), ("BG_FILE", bg_file),
        ("DIRAC_VAR", args.dirac_var), ("DIRAC_LEVEL", args.dirac_level),
        ("DIRAC_LAT", args.dirac_lat), ("DIRAC_LON", args.dirac_lon),
        ("BUMP_NP", args.bump_np if args.bump_np is not None else "(auto-detectado a seguir)"),
    ]:
        print(f"{label:16s}= {val}")
    print()

    # ---- checagens (arquivos independentes do numero de ranks) ----
    required = [
        Path(EXEDIR) / "mpasjedi_error_covariance_toolbox.x", Path(GRAPH_FILE), Path(INVARIANT_FILE),
        init_file, bg_file, stddev_file,
        dir_nicas_merge / "mpas_nicas.nc", dir_vbal / "mpas_vbal.nc",
    ]
    missing = [f for f in required if not f.exists()]
    if missing:
        for f in missing:
            print(f"ERRO: arquivo nao encontrado: {f}")
        sys.exit(1)

    # ---- BUMP_NP: explicito ou detectado automaticamente dos arquivos locais ----
    if args.bump_np is not None:
        bump_np_pad = f"{args.bump_np:06d}"
    else:
        vbal_pad = detect_bump_pad(dir_vbal, "mpas_vbal_local")
        nicas_pad = detect_bump_pad(dir_nicas_merge, "mpas_nicas_local")
        if vbal_pad != nicas_pad:
            print(f"AVISO: VBAL tem {int(vbal_pad)} ranks locais mas NICAS tem {int(nicas_pad)} "
                  f"-- usando o pad do VBAL ({vbal_pad}). Confira se ambos foram calibrados "
                  f"com o mesmo --ntasks.")
        bump_np_pad = vbal_pad
        print(f"BUMP_NP detectado automaticamente = {int(bump_np_pad)} (pad={bump_np_pad})")

    workdir.mkdir(parents=True, exist_ok=True)

    # ---- links principais ----
    link(Path(GRAPH_FILE), workdir / f"x1.{args.res}.graph.info.part.{args.ntasks}")
    link(Path(INVARIANT_FILE), workdir / f"x1.{args.res}.invariant.nc")
    link(init_file, workdir / f"x1.{args.res}.init.nc")
    link(bg_file, workdir / f"templateFields.{args.res}.nc")
    link(bg_file, workdir / "background.nc")
    link(bg_file, workdir / "control.nc")
    link(bg_file, workdir / "ensemble.nc")

    for f in PHYSICS_TABLE_FILES:
        src = Path(PHYSFILESDIR) / f
        if src.is_file():
            link(src, workdir / f)

    (workdir / "geovars.yaml").write_text(GEOVARS_YAML)
    (workdir / "keptvars.yaml").write_text(KEPTVARS_YAML)

    (workdir / "stream_list.atmosphere.background").write_text(STREAM_LIST_BACKGROUND)
    (workdir / "stream_list.atmosphere.control").write_text(STREAM_LIST_CONTROL)
    (workdir / "stream_list.atmosphere.analysis").write_text(STREAM_LIST_ANALYSIS)
    (workdir / "stream_list.atmosphere.ensemble").write_text(STREAM_LIST_ENSEMBLE)

    (workdir / "namelist.atmosphere").write_text(build_namelist(args.res, namelist_date))
    (workdir / "streams.atmosphere").write_text(build_streams(args.res))

    (workdir / "run_dirac.yaml").write_text(build_dirac_yaml(
        date_yaml, str(dir_nicas_merge), str(stddev_file), str(dir_vbal),
        args.dirac_var, args.dirac_level, args.dirac_lat, args.dirac_lon,
    ))
    pbs_path = workdir / "run_dirac.pbs"
    pbs_path.write_text(build_pbs_script(
        str(workdir), args.pbs_queue, args.ntasks, args.pbs_walltime, args.pbs_jobname, EXEDIR
    ))
    pbs_path.chmod(0o755)

    if args.no_submit:
        print("=" * 47)
        print("[--no-submit] Arquivos gerados -- nao submetido")
        print("=" * 47)
        return

    print()
    print("=" * 47)
    print("Submetendo DIRAC...")
    print("=" * 47)
    result = subprocess.run(["qsub", "run_dirac.pbs"], cwd=workdir, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ERRO ao submeter qsub: {result.stderr}")
    jobid = result.stdout.strip()
    (workdir / "job_id.txt").write_text(jobid + "\n")
    print(f"JOBID = {jobid}")
    print()
    print(f"Saida esperada: {workdir}/mpas.dirac.nc")
    print(f"Monitorar: qstat {jobid}")
    print(f"Log: {workdir}/dirac_job.out")
    print(f"Log: {workdir}/run_dirac.runlog")


if __name__ == "__main__":
    main()
