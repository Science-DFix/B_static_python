#!/usr/bin/env python3
"""Porte de 5_SO.bash: Single-Obs Test -- roda o 3DVar de verdade
(mpasjedi_variational.x) com UMA pseudo-observacao pontual (T e vento U),
usando a B ESTATICA PURA (VBAL + HDIAG/stddev + NICAS ja calibrados pelos
scripts anteriores). O incremento resultante (an - bg) mostra a resposta
espacial da B a um impulso pontual -- e o teste de sanidade classico para
validar visualmente se a B calibrada esta razoavel antes de usar em
producao real.

MOTOR NUMERICO: mpasjedi_variational.x via MPI, binario real, nao
reimplementado -- este script so orquestra (links, namelist/streams/YAML/
PBS, qsub), igual aos demais.

A versao bash original (GEN_B/5_SO.bash) ja e a mais madura -- documenta
14 correcoes proprias em relacao a uma versao ainda mais antiga (achada na
pasta de rascunhos do Diego, sem nenhuma mencao a hidrometeoros: este
teste sempre foi so sobre as 5 variaveis do grupo 1). Portado direto dela,
sem blend com a versao antiga.

DIFERENTE DOS SCRIPTS 1/2a/3 (que so precisam de --bg-idate +
--analysis-date): aqui BG_FILE e INIT_FILE vem do MESMO ciclo (--ciclo),
igual ao 2b -- e o mpasout/init.nc daquele proprio ciclo (T+0), nao um
prognostico de um ciclo anterior. Mantido o nome "ciclo" do bash original
para nao confundir quem ja conhece o script.

Pseudo-observacao (posicao/valores): sao parametros de EXPERIMENTO, nao
constantes do metodo -- todos viram CLI (--so-lat/--so-lon/--so-pres/...),
com os mesmos defaults do bash (Sao Paulo, ~800 hPa, T e vento U).

geovars.yaml e COPIADO (nao symlinkado) do build, igual ao bash original
(FIX-3 do proprio script: symlink ficava desatualizado entre builds).

BUMP_NP (quantos ranks os arquivos locais de VBAL/NICAS tem) e DETECTADO
AUTOMATICAMENTE a partir dos nomes reais dos arquivos ja presentes em
DIR_VBAL/DIR_NICAS (ver mpas_common.detect_bump_pad) -- nao precisa mais
bater manualmente com o --ntasks usado em 1_run_vbal.py/3_run_nicas_split.py.
Funciona com qualquer numero de ranks (32/64/128/512/...) sem mudar nada
aqui; --bump-np so existe para FORCAR um valor se precisar.

DIR_GENB vem de 0_link_samples.py -- mesma fonte canonica dos demais
scripts de treino. DIR_VBAL/DIR_HDIAG/DIR_NICAS sao as SAIDAS dos scripts
1 (VBAL), 2c (merge dos diagnosticos) e 4 (merge do NICAS).

Uso:
    python3 5_SO.py --ciclo YYYYMMDDHH
    python3 5_SO.py --ciclo YYYYMMDDHH --no-submit
"""

import argparse
import importlib.util
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_link_samples = _load_module("link_samples", "0_link_samples.py")
DIR_GENB = _link_samples.DIR_GENB
from mpas_common import detect_bump_pad  # noqa: E402

# ============================================================
# Caminhos fixos do ambiente JACI (iguais ao script bash em producao).
# ============================================================
DIR_BASE = "/lustre/projetos/satdas/diego_workdir"
DIR_SOURCE = f"{DIR_BASE}/SOURCE"
FILE_BASE = f"{DIR_SOURCE}/FILE_BASE"
DIR_PREV = f"{DIR_SOURCE}/dataout/PREV_MPAS"
INIT_DIR = f"{DIR_SOURCE}/rodadas/MPAS-A"
ENV_SCRIPT = "/p/projetos/satdas/diego_workdir/env_wrf_wps.bash"

# NOTA: aponta para mpas-bundle-3.0.2 especificamente (nao o symlink
# generico "mpas-bundle") -- fiel ao bash original, preservado tal qual.
OBSOP_MAP = f"{DIR_BASE}/mpas-bundle-3.0.2/mpas-jedi/test/testinput/obsop_name_map.yaml"

RES = "163842"
NP = 64
GRAPH_NP = NP

PBS_QUEUE = "pesqextra"
PBS_WALLTIME = "01:00:00"

DATE_FMT = "%Y%m%d%H"

# Defaults da pseudo-obs (Sao Paulo, ~800 hPa) -- ver docstring.
SO_LAT = -23.55
SO_LON = 313.40  # 360 - 46.6 (convencao MPAS 0-360)
SO_PRES = 80000.0
SO_T_ERROR = 1.0
SO_T_OBS = 291.0
SO_U_ERROR = 1.0
SO_U_OBS = 1.0

INIT_FALLBACK_DATE = "2026010100"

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

STREAM_LIST_BACKGROUND = """cldfrac
ivgtyp
isltyp
lai
landmask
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
znt
t2m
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
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2026010300)")


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def build_namelist(res: str, date_nml: str) -> str:
    return f"""&nhyd_model
    config_dt = 360
    config_start_time = '{date_nml}'
    config_run_duration = '0_06:00:00'
    config_split_dynamics_transport = true
    config_number_of_sub_steps = 2
    config_dynamics_split_steps = 3
    config_horiz_mixing = '2d_smagorinsky'
    config_len_disp = 60000.0
    config_visc4_2dsmag = 0.05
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
&restart
    config_do_restart = false
    config_do_DAcycling = false
/
&physics
    config_sst_update = false
    config_radtlw_interval = '00:30:00'
    config_radtsw_interval = '00:30:00'
    config_bucket_update = 'none'
    config_physics_suite = 'mesoscale_reference'
/
&soundings
    config_sounding_interval = 'none'
/
&IAU
    config_IAU_option = 'off'
    config_IAU_window_length_s = 21600.
/
&assimilation
    config_jedi_da = true
/
"""


def build_streams(res: str) -> str:
    return f"""<streams>

<immutable_stream name="invariant"
                  type="input"
                  filename_template="x1.{res}.invariant.nc"
                  io_type="pnetcdf,cdf5"
                  input_interval="initial_only" />

<immutable_stream name="input"
                  type="input"
                  filename_template="mpasin.$Y-$M-$D_$h.$m.$s.nc"
                  io_type="pnetcdf,cdf5"
                  input_interval="initial_only" />

<immutable_stream name="da_state"
                  type="input;output"
                  filename_template="mpasout.$Y-$M-$D_$h.$m.$s.nc"
                  packages="jedi_da"
                  io_type="pnetcdf,cdf5"
                  input_interval="initial_only"
                  output_interval="0_06:00:00" />

<stream name="background"
        type="input;output"
        io_type="pnetcdf,cdf5"
        filename_template="background.nc"
        input_interval="initial_only"
        output_interval="0_06:00:00"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.background"/>
</stream>

<stream name="analysis"
        type="output"
        io_type="pnetcdf,cdf5"
        filename_template="an.$Y-$M-$D_$h.$m.$s.nc"
        output_interval="0_06:00:00"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.analysis"/>
</stream>

<stream name="control"
        type="input;output"
        io_type="pnetcdf,cdf5"
        filename_template="control.nc"
        input_interval="initial_only"
        output_interval="0_06:00:00"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.control"/>
</stream>

<stream name="ensemble"
        type="input;output"
        io_type="pnetcdf,cdf5"
        filename_template="ensemble.nc"
        input_interval="initial_only"
        output_interval="0_06:00:00"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.ensemble"/>
</stream>

<stream name="output"
        type="none"
        filename_template="output.nc"
        output_interval="none" />

<stream name="diagnostics"
        type="none"
        filename_template="diagnostics.nc"
        output_interval="none" />

</streams>
"""


def build_so_yaml(date_file: str, date_yaml: str, time_window_begin: str,
                   so_lat: float, so_lon: float, so_pres: float,
                   so_t_error: float, so_t_obs: float, so_u_error: float, so_u_obs: float) -> str:
    return f"""# ==============================================================================
# Single-Obs Test -- B estatica pura
# Pseudo-obs: T e U em ({so_lat}, {so_lon}), {so_pres} Pa
# Gerado por 5_SO.py em {datetime.now():%Y-%m-%d %H:%M:%S}
# ==============================================================================

_obs error diagonal: &ObsErrorDiagonal
  covariance model: diagonal

_get values: &GetValues
  nnearest: 3

output:
  filename: ./an.$Y-$M-$D_$h.$m.$s.nc
  stream name: analysis

variational:
  minimizer:
    algorithm: DRPCG
  iterations:
  - geometry:
      nml_file: ./namelist.atmosphere
      streams_file: ./streams.atmosphere
      deallocate non-da fields: true
      interpolation type: unstructured
    gradient norm reduction: 1e-3
    diagnostics:
      departures: ombg
    ninner: 50

final:
  diagnostics:
    departures: oman

cost function:
  cost type: 3D-Var
  time window:
    begin: {time_window_begin}
    length: PT6H
  jb evaluation: false
  geometry:
    nml_file: ./namelist.atmosphere
    streams_file: ./streams.atmosphere
    deallocate non-da fields: true
    interpolation type: unstructured
  analysis variables: &incvars
  - spechum
  - surface_pressure
  - temperature
  - uReconstructMeridional
  - uReconstructZonal
  background:
    state variables: [spechum,surface_pressure,temperature,uReconstructMeridional,
                      uReconstructZonal,theta,rho,u,qv,pressure,landmask,xice,
                      snowc,skintemp,ivgtyp,isltyp,snowh,vegfra,u10,v10,lai,
                      smois,tslb,pressure_p]
    filename: ./bg.{date_file}.nc
    date: &analysisDate {date_yaml}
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
          data directory: .
          files prefix: mpas
        drivers:
          multivariate strategy: univariate
          read local nicas: true
        grids:
        - model:
            variables: [stream_function, velocity_potential, temperature, spechum]
        - model:
            variables: [surface_pressure]
    saber outer blocks:
    - saber block name: StdDev
      read:
        model file:
          filename: ./mpas.stddev.nc
          date: *analysisDate
          stream name: control
    - saber block name: BUMP_VerticalBalance
      read:
        io:
          data directory: ./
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
      output variables: *incvars

  observations:
    observers:
    - obs space:
        name: SO_T
        simulated variables: [airTemperature]
        obsdatain:
          engine:
            type: GenList
            lats: [{so_lat}]
            lons: [{so_lon}]
            vert coord type: pressure
            vert coords: [{so_pres}]
            dateTimes: [0]
            epoch: "seconds since {date_yaml}"
            obs errors: [{so_t_error}]
            obs values: [{so_t_obs}]
        obsdataout:
          engine:
            type: H5File
            obsfile: ./obsout_SO_T.h5
      obs error: *ObsErrorDiagonal
      obs operator:
        name: VertInterp
    - obs space:
        name: SO_U
        simulated variables: [windEastward]
        obsdatain:
          engine:
            type: GenList
            lats: [{so_lat}]
            lons: [{so_lon}]
            vert coord type: pressure
            vert coords: [{so_pres}]
            dateTimes: [0]
            epoch: "seconds since {date_yaml}"
            obs errors: [{so_u_error}]
            obs values: [{so_u_obs}]
        obsdataout:
          engine:
            type: H5File
            obsfile: ./obsout_SO_U.h5
      obs error: *ObsErrorDiagonal
      obs operator:
        name: VertInterp
"""


def build_pbs_script(workdir: str, queue: str, np: int, walltime: str, env_script: str,
                      exedir: str, date_file: str) -> str:
    return f"""#!/bin/bash
#PBS -S /bin/bash
#PBS -q {queue}
#PBS -l select=1:ncpus={np}:mpiprocs={np}
#PBS -l walltime={walltime}
#PBS -N SO_Test
#PBS -j oe
#PBS -o {workdir}/so_job.out

source {env_script}

export OMP_NUM_THREADS=1
export GFORTRAN_CONVERT_UNIT='big_endian:101-200'
ulimit -s unlimited

cd {workdir} || exit 1

echo "Single-Obs Test iniciado: $(date)"
echo "YAML: run_SO.yaml"
echo ""

mpiexec -n {np} -iface hsn0 -bind-to core -launcher fork \\
    {exedir}/mpasjedi_variational.x \\
    ./run_SO.yaml ./run_SO.runlog 2>&1

RC=$?
echo ""
echo "Single-Obs Test concluido: $(date) -- exit code ${{RC}}"

if [ ${{RC}} -eq 0 ] && grep -q "OOPS Ending" ./run_SO.runlog 2>/dev/null; then
    echo "SUCESSO -- an.{date_file}.nc contem o incremento"
    echo "  Para visualizar: ncdiff an.{date_file}.nc bg.{date_file}.nc increment.nc"
else
    echo "FALHA -- verifique run_SO.runlog"
    tail -20 ./run_SO.runlog 2>/dev/null
fi
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ciclo", type=parse_date, required=True,
                    help="Ciclo (idate = valid time, T+0) cujo mpasout/init.nc serao usados "
                         "como background/geometria (YYYYMMDDHH)")
    p.add_argument("--precision", choices=["single", "double"], default="single")
    p.add_argument("--dir-genb", default=DIR_GENB)
    p.add_argument("--dir-prev", default=DIR_PREV)
    p.add_argument("--env-script", default=ENV_SCRIPT)
    p.add_argument("--obsop-map", default=OBSOP_MAP)
    p.add_argument("--init-fallback-date", default=INIT_FALLBACK_DATE,
                    help="Se o init.nc do proprio --ciclo nao existir, tenta este (YYYYMMDDHH)")
    p.add_argument("--res", default=RES)
    p.add_argument("--np", type=int, default=NP)
    p.add_argument("--bump-np", type=int, default=None,
                    help="Numero de ranks dos arquivos locais VBAL/NICAS a linkar. Se omitido, "
                         "DETECTADO AUTOMATICAMENTE a partir dos arquivos ja presentes em "
                         "DIR_VBAL/DIR_NICAS -- so passe para forcar um valor.")
    p.add_argument("--pbs-queue", default=PBS_QUEUE)
    p.add_argument("--pbs-walltime", default=PBS_WALLTIME)
    p.add_argument("--so-lat", type=float, default=SO_LAT)
    p.add_argument("--so-lon", type=float, default=SO_LON, help="Convencao MPAS 0-360")
    p.add_argument("--so-pres", type=float, default=SO_PRES, help="Pa")
    p.add_argument("--so-t-error", type=float, default=SO_T_ERROR)
    p.add_argument("--so-t-obs", type=float, default=SO_T_OBS)
    p.add_argument("--so-u-error", type=float, default=SO_U_ERROR)
    p.add_argument("--so-u-obs", type=float, default=SO_U_OBS)
    p.add_argument("--no-submit", action="store_true",
                    help="So prepara o diretorio/YAML/PBS, nao roda qsub (para inspecionar antes)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    dir_build = f"{DIR_BASE}/build-mpich" if args.precision == "double" else f"{DIR_BASE}/build-mpich-single"
    rrtmg_suffix = ".DBL" if args.precision == "double" else ""
    exedir = f"{dir_build}/bin"
    dir_physics = Path(f"{dir_build}/_deps/mpas_data-src/atmosphere/physics_wrf/files")

    dir_proc = Path(args.dir_genb) / "proc"
    dir_vbal = dir_proc / "VBAL"
    dir_hdiag = dir_proc / "HDIAG_VAR" / "merge"
    dir_nicas = dir_proc / "NICAS.split" / "merge"
    workdir = dir_proc / "SO"

    date_file = f"{args.ciclo:%Y-%m-%d_%H}.00.00"
    date_yaml = f"{args.ciclo:%Y-%m-%dT%H}:00:00Z"
    date_nml = f"{args.ciclo:%Y-%m-%d_%H}:00:00"
    time_window_begin = f"{args.ciclo - timedelta(hours=3):%Y-%m-%dT%H}:00:00Z"

    bg_file = Path(args.dir_prev) / f"{args.ciclo:%Y%m%d%H}" / f"mpasout.{date_file}.nc"
    init_file = Path(INIT_DIR) / f"{args.ciclo:%Y%m%d%H}" / f"x1.{args.res}.init.nc"
    if not init_file.is_file():
        fallback = Path(INIT_DIR) / args.init_fallback_date / f"x1.{args.res}.init.nc"
        print(f"AVISO: {init_file} nao encontrado -- usando fallback {fallback}")
        init_file = fallback

    graph = Path(FILE_BASE) / "60km" / f"x1.{args.res}.graph.info.part.{args.np}"
    invariant = Path(FILE_BASE) / "invariant" / f"x1.{args.res}.invariant.nc"

    print("=" * 47)
    print("5) SINGLE-OBS TEST")
    print("=" * 47)
    for label, val in [
        ("workdir", workdir), ("BG_FILE", bg_file), ("INIT_FILE", init_file),
        ("CICLO", f"{args.ciclo:%Y%m%d%H}"), ("DATE_YAML", date_yaml),
        ("TIME_WINDOW_BEGIN", time_window_begin), ("PRECISION", args.precision),
        ("DIR_BUILD", dir_build), ("NP", args.np),
        ("BUMP_NP", args.bump_np if args.bump_np is not None else "(auto-detectado a seguir)"),
    ]:
        print(f"{label:18s}= {val}")
    print()

    # ---- checagens ----
    required = [
        Path(exedir) / "mpasjedi_variational.x", graph, invariant, init_file, bg_file,
        dir_hdiag / "mpas.stddev.nc", dir_nicas / "mpas_nicas.nc", dir_vbal / "mpas_vbal.nc",
    ]
    missing = [f for f in required if not f.exists()]
    if missing:
        for f in missing:
            print(f"ERRO: arquivo nao encontrado: {f}")
        sys.exit(1)

    if args.bump_np is not None:
        bump_np_pad = f"{args.bump_np:06d}"
    else:
        vbal_pad = detect_bump_pad(dir_vbal, "mpas_vbal_local")
        nicas_pad = detect_bump_pad(dir_nicas, "mpas_nicas_local")
        if vbal_pad != nicas_pad:
            print(f"AVISO: VBAL tem {int(vbal_pad)} ranks locais mas NICAS tem {int(nicas_pad)} "
                  f"-- usando o pad do VBAL ({vbal_pad}). Confira se ambos foram calibrados "
                  f"com o mesmo --ntasks.")
        bump_np_pad = vbal_pad
        print(f"BUMP_NP detectado automaticamente = {int(bump_np_pad)} (pad={bump_np_pad})")

    workdir.mkdir(parents=True, exist_ok=True)

    # ---- limpeza de links de uma rodada anterior ----
    for name in (
        f"x1.{args.res}.graph.info.part.{args.np}", f"x1.{args.res}.invariant.nc",
        f"mpasin.{date_file}.nc", f"mpasout.{date_file}.nc", f"templateFields.{args.res}.nc",
        f"bg.{date_file}.nc", "background.nc", "control.nc", "ensemble.nc",
        "mpas_vbal.nc", "mpas.stddev.nc", "mpas_nicas.nc", "obsop_name_map.yaml",
    ):
        f = workdir / name
        if f.is_symlink() or f.exists():
            f.unlink()

    # ---- links: malha/decomposicao ----
    link(graph, workdir / f"x1.{args.res}.graph.info.part.{args.np}")
    link(invariant, workdir / f"x1.{args.res}.invariant.nc")

    # ---- input/background (varios aliases) ----
    link(bg_file, workdir / f"mpasin.{date_file}.nc")
    link(bg_file, workdir / f"mpasout.{date_file}.nc")
    link(bg_file, workdir / f"templateFields.{args.res}.nc")
    link(bg_file, workdir / f"bg.{date_file}.nc")
    link(bg_file, workdir / "background.nc")
    link(bg_file, workdir / "control.nc")
    link(bg_file, workdir / "ensemble.nc")

    # ---- analise: copia do BG (sera sobrescrita pelo 3DVar) ----
    an_file = workdir / f"an.{date_file}.nc"
    import shutil
    shutil.copyfile(bg_file, an_file)

    # ---- tabelas fisicas (glob, igual ao bash) ----
    for f in list(dir_physics.glob("*.TBL")) + [dir_physics / "VERSION", dir_physics / "COMPATIBILITY"]:
        if f.is_file():
            link(f, workdir / f.name)
    for f in dir_physics.glob("*DATA"):
        if f.name in ("RRTMG_SW_DATA", "RRTMG_LW_DATA"):
            continue
        link(f, workdir / f.name)
    for tbl in ("RRTMG_SW_DATA", "RRTMG_LW_DATA"):
        src = dir_physics / f"{tbl}{rrtmg_suffix}"
        if not src.is_file():
            sys.exit(f"ERRO: tabela RRTMG nao encontrada para --precision={args.precision}: {src}")
        link(src, workdir / tbl)

    # ---- B estatica: links globais ----
    link(dir_vbal / "mpas_vbal.nc", workdir / "mpas_vbal.nc")
    link(dir_hdiag / "mpas.stddev.nc", workdir / "mpas.stddev.nc")
    link(dir_nicas / "mpas_nicas.nc", workdir / "mpas_nicas.nc")

    # ---- B estatica: links locais (BUMP_NP_PAD) ----
    for pattern in (f"mpas_vbal_local_{bump_np_pad}-*.nc", f"mpas_sampling_local_{bump_np_pad}-*.nc"):
        for f in dir_vbal.glob(pattern):
            link(f, workdir / f.name)
    for pattern in (f"mpas_nicas_local_{bump_np_pad}-*.nc", f"mpas_nicas_grids_local_{bump_np_pad}-*.nc"):
        for f in dir_nicas.glob(pattern):
            link(f, workdir / f.name)

    # ---- obsop_name_map ----
    if Path(args.obsop_map).is_file():
        link(Path(args.obsop_map), workdir / "obsop_name_map.yaml")

    # ---- geovars.yaml: COPIA do build (nao symlink -- FIX-3 do bash original) ----
    geovars_build = Path(dir_build) / "mpas-jedi" / "test" / "geovars.yaml"
    if not geovars_build.is_file():
        sys.exit(f"ERRO: geovars.yaml nao encontrado em {geovars_build}")
    shutil.copyfile(geovars_build, workdir / "geovars.yaml")

    (workdir / "keptvars.yaml").write_text(KEPTVARS_YAML)

    # ---- stream lists ----
    (workdir / "stream_list.atmosphere.background").write_text(STREAM_LIST_BACKGROUND)
    (workdir / "stream_list.atmosphere.control").write_text(STREAM_LIST_CONTROL)
    (workdir / "stream_list.atmosphere.analysis").write_text(STREAM_LIST_ANALYSIS)
    (workdir / "stream_list.atmosphere.ensemble").write_text(STREAM_LIST_ENSEMBLE)

    # ---- namelist / streams ----
    (workdir / "namelist.atmosphere").write_text(build_namelist(args.res, date_nml))
    (workdir / "streams.atmosphere").write_text(build_streams(args.res))

    # ---- YAML ----
    (workdir / "run_SO.yaml").write_text(build_so_yaml(
        date_file, date_yaml, time_window_begin,
        args.so_lat, args.so_lon, args.so_pres,
        args.so_t_error, args.so_t_obs, args.so_u_error, args.so_u_obs,
    ))

    print("Arquivos gerados em", workdir)
    print("  run_SO.yaml, namelist.atmosphere, streams.atmosphere, geovars.yaml, keptvars.yaml")
    print("  stream_list.atmosphere.{background,control,analysis,ensemble}")
    print()

    # ---- PBS ----
    pbs_path = workdir / "run_SO.pbs"
    pbs_path.write_text(build_pbs_script(
        str(workdir), args.pbs_queue, args.np, args.pbs_walltime, args.env_script, exedir, date_file
    ))
    pbs_path.chmod(0o755)

    if args.no_submit:
        print("=" * 47)
        print("[--no-submit] Arquivos gerados -- nao submetido")
        print(f"  Para submeter: cd {workdir} && qsub run_SO.pbs")
        print("=" * 47)
        return

    print("=" * 47)
    print("Submetendo Single-Obs Test...")
    print("=" * 47)
    result = subprocess.run(["qsub", "run_SO.pbs"], cwd=workdir, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ERRO ao submeter qsub: {result.stderr}")
    jobid = result.stdout.strip()
    (workdir / "job_id.txt").write_text(jobid + "\n")
    print(f"JOB_ID = {jobid}")
    print()
    print(f"Monitorar : qstat {jobid}")
    print(f"Log PBS   : {workdir}/so_job.out")
    print(f"Log JEDI  : {workdir}/run_SO.runlog")
    print(f"Obsout T  : {workdir}/obsout_SO_T.h5")
    print(f"Obsout U  : {workdir}/obsout_SO_U.h5")
    print()
    print("Pos-processamento:")
    print(f"  ncdiff an.{date_file}.nc bg.{date_file}.nc increment.nc")


if __name__ == "__main__":
    main()
