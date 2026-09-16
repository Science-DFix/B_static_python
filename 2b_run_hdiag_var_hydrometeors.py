#!/usr/bin/env python3
"""Porte de 2b_run_hdiag_var_hydrometeors.bash: HDIAG_VAR vargroup2, os
comprimentos de correlacao dos hidrometeoros (qc/qi/qr/qs/qg). Mesmo motor
numerico (mpasjedi_error_covariance_toolbox.x via MPI); este script so
orquestra.

"PULO DO GATO" (aviso do Diego): este script SO faz sentido rodar se os
hidrometeoros foram de fato gerados no pre-processamento -- o que HOJE nao
acontece por padrao (ver prep/4_add_variables.py, flag --with-hydrometeors,
default desligada). Por isso este script CHECA sozinho, antes de preparar
qualquer coisa, se qc/qi/qr/qs/qg existem no primeiro sample e no
background; se nao existirem, ele AVISA e SAI LIMPO (exit 0, nao erro) --
pode ser chamado sempre, incondicionalmente, dentro de um runner maior, e
so "acorda" de fato quando --with-hydrometeors for ligado la no script 4 e
o pipeline for re-rodado. O bash original tratava isso como erro fatal
(exit 1); aqui vira no-op deliberado, para deixar o script "pronto para o
futuro" sem travar o resto da receita.

DIFERENCAS DELIBERADAS preservadas do bash original (nao sao bugs):
- Usa DIR_SAMPLES (amostras balanceadas), NAO samplesUnbalanced -- os
  hidrometeoros nao fazem parte do BUMP_VerticalBalance (script 1/2a), entao
  nao ha nada pra "desbalancear" aqui.
- BUILDROOT, GRAPH_FILE (128 tasks, malha em FILE_BASE/60km) e a dupla
  source (lmod + spack_env_for_mpas_bundle, EM VEZ do env_wrf_wps.bash usado
  por 1_run_vbal.py/2a) sao TODOS diferentes dos usados em 1/2a no bash
  original -- fielmente preservados aqui, nao unificados por padrao (o
  script 2b parece vir de uma preparacao de ambiente mais antiga/paralela).
  Todos expostos como --overrides caso o ambiente na JACI tenha mudado.
- streams.atmosphere e namelist.atmosphere NAO sao gerados do zero (ao
  contrario de 1/2a): streams.atmosphere segue um template proprio (com
  streams extras: output, diagnostics, iau, lbc_in) e namelist.atmosphere e
  COPIADO da rodada real do MPAS (PREV_MPAS/<bg-idate>/namelist.atmosphere),
  so injetando/garantindo o bloco &assimilation.
- keptvars.yaml e escrito com conteudo proprio (campos de hidrometeoros +
  termodinamicos), nao simlinkado do JEDI_TEST_BUILD_DIR como em 1/2a.

SIMPLIFICACAO deliberada: o bash calculava run_duration via uma funcao
diffdate(LABELI, LABELF), mas essa variavel nunca era usada em lugar
nenhum do template (codigo morto) -- omitida aqui. LABELF tambem nao
sobra necessidade: o background aqui e o proprio history no instante
inicial da rodada (fhr=0), entao so precisamos de UMA data (--bg-idate).

ENV_SCRIPT (para checagens locais como ncdump) e DIR_PREV vem de
prep/run_prep_pipeline.py; DIR_GENB vem de 0_link_samples.py -- mesmas
fontes canonicas usadas por 1_run_vbal.py/2a_run_hdiag_var.py.

Uso:
    python3 2b_run_hdiag_var_hydrometeors.py --bg-idate YYYYMMDDHH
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
from run_prep_pipeline import DIR_PREV as PREP_DIR_PREV  # noqa: E402


def _load_module(name: str, filename: str):
    """Carrega um script local cujo nome comeca com digito (nao e importavel
    com `import` normal -- ver 0_link_samples.py, 3_convert_uv_to_psichi.py etc.)."""
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_link_samples = _load_module("link_samples", "0_link_samples.py")

# ============================================================
# Caminhos fixos do ambiente JACI. DIR_PREV vem do pre-processamento;
# DIR_GENB vem de 0_link_samples.py (ver docstring acima).
# ============================================================
DIR_GENB = _link_samples.DIR_GENB
DIR_PREV = PREP_DIR_PREV

# NOTA: BUILDROOT/GRAPH/INVARIANT diferentes dos usados em 1/2a -- fiel ao
# bash 2b original, nao e erro de digitacao (ver docstring).
BUILDROOT = "/lustre/projetos/satdas/diego_workdir/build-jedi"
EXEDIR = f"{BUILDROOT}/bin"
PHYSFILESDIR = f"{BUILDROOT}/_deps/mpas_data-src/atmosphere/physics_wrf/files"
BUNDLECODE = "/lustre/projetos/satdas/diego_workdir/mpas-bundle"
GRAPH_FILE = "/lustre/projetos/satdas/diego_workdir/SOURCE/FILE_BASE/60km/x1.163842.graph.info.part.128"
INVARIANT_FILE = "/lustre/projetos/satdas/diego_workdir/SOURCE/FILE_BASE/invariant/x1.163842.invariant.nc"

# Dupla source usada dentro do PBS deste script especifico (nao ENV_SCRIPT/env_wrf_wps.bash).
SPACK_LMOD_INIT = ("/lustre/projetos/satdas/opt/spack/linux-sles15-zen4/gcc-13.3.0/"
                    "lmod-8.7.37-6uohtfnul3kvi74dn5y2gj4dkj2hd77p/lmod/lmod/init/bash")
SPACK_ENV_SCRIPT = "/lustre/projetos/satdas/diego_workdir/spack_env_for_mpas_bundle/gcc13.3-openmpi.sh"

# ============================================================
# Parametros do treino (o que muda entre experimentos).
# ============================================================
NTASKS = 128
RES = "163842"
SAMPLE_PREFIX = "PTB_f48mf24"
HYDROMETEOR_VARS = ["qc", "qi", "qr", "qs", "qg"]

PBS_QUEUE = "pesqmidi"
PBS_WALLTIME = "02:00:00"
PBS_JOBNAME = "MPAS_HDIAG_VAR_G2"

PHYSICS_TABLE_FILES = [
    "GENPARM.TBL", "LANDUSE.TBL", "SOILPARM.TBL", "VEGPARM.TBL",
    "COMPATIBILITY", "VERSION", "CAM_ABS_DATA.DBL", "CAM_AEROPT_DATA.DBL",
    "OZONE_DAT.TBL", "OZONE_LAT.TBL", "OZONE_PLEV.TBL",
    "RRTMG_LW_DATA", "RRTMG_LW_DATA.DBL", "RRTMG_SW_DATA", "RRTMG_SW_DATA.DBL",
]

DATE_FMT = "%Y%m%d%H"


def parse_date(s: str) -> datetime:
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2026010100)")


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def has_vars(ncfile: Path, varnames) -> list:
    """Retorna a sublista de varnames que NAO estao presentes em ncfile."""
    with netCDF4.Dataset(ncfile, "r") as ds:
        return [v for v in varnames if v not in ds.variables]


def patch_assimilation_block(text: str) -> str:
    """Garante '&assimilation / config_jedi_da = true /' no namelist,
    substituindo o conteudo do bloco se ja existir (mesma logica do awk
    original) ou anexando um novo bloco no fim."""
    lines = text.splitlines()
    out = []
    inassim = False
    wrote = False
    for line in lines:
        if not inassim and line.strip() == "&assimilation":
            out.append("&assimilation")
            out.append("    config_jedi_da = true")
            inassim = True
            wrote = True
            continue
        if inassim and line.strip() == "/":
            out.append("/")
            inassim = False
            continue
        if not inassim:
            out.append(line)
    if not wrote:
        out += ["", "&assimilation", "    config_jedi_da = true", "/"]
    return "\n".join(out) + "\n"


def build_streams(res: str) -> str:
    return f"""<streams>
<immutable_stream name="invariant"
                  type="input"
                  precision="single"
                  filename_template="x1.{res}.invariant.nc"
                  input_interval="initial_only" />

<immutable_stream name="input"
                  type="input"
                  precision="single"
                  filename_template="templateFields.{res}.nc"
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

<immutable_stream name="iau"
                  type="none"
                  filename_template="x1.{res}.AmB.$Y-$M-$D_$h.$m.$s.nc"
                  filename_interval="none"
                  packages="iau"
                  input_interval="none" />

<immutable_stream name="lbc_in"
                  type="input"
                  io_type="pnetcdf,cdf5"
                  filename_template="lbc.$Y-$M-$D_$h.$m.$s.nc"
                  filename_interval="input_interval"
                  packages="limited_area"
                  input_interval="3:00:00" />

</streams>
"""


KEPTVARS_YAML = """fields:
  - qc
  - qi
  - qr
  - qs
  - qg
  - theta
  - pressure
  - pressure_base
  - rho
  - temperature
  - relhum
  - spechum
"""


def build_hdiag_g2_yaml(date_yaml: str, date_file: str, dir_samples: str,
                         sample_prefix: str, nmembers: int) -> str:
    return f"""_member config: &memberConfig
  state variables: &vars
    - qc
    - qi
    - qr
    - qs
    - qg
  date: &date '{date_yaml}'
  stream name: control
  transform model to analysis: false

geometry:
  nml_file: "./namelist.atmosphere"
  streams_file: "./streams.atmosphere"
  fields:
    - qc
    - qi
    - qr
    - qs
    - qg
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
        filename: {dir_samples}/{sample_prefix}_%iMember%.nc
      pattern: "%iMember%"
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
        computation grid size: 24000
        diagnostic grid size: 1000
        distance classes: 20
        distance class width: 200.0e3
        reduced levels: 10
        local diagnostic: true
        averaging length-scale: 3000.0e3

      variance:
        objective filtering: true
        filtering iterations: 1
        initial length-scale:
          - variables:
              - qc
              - qi
              - qr
              - qs
              - qg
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
                      spack_lmod_init: str, spack_env_script: str, exedir: str) -> str:
    return f"""#!/bin/bash
#PBS -S /bin/bash
#PBS -q {queue}
#PBS -l select=1:ncpus={ntasks}:mpiprocs={ntasks}
#PBS -l walltime={walltime}
#PBS -N {jobname}
#PBS -j oe
#PBS -o {workdir}/hdiag_g2_job.out

source {spack_lmod_init}
source {spack_env_script}

export NP={ntasks}
export OMP_NUM_THREADS=1
ulimit -s unlimited
export GFORTRAN_CONVERT_UNIT='big_endian:101-200'

cd {workdir} || exit 1

echo "===== namelist.atmosphere ====="
cat namelist.atmosphere
echo "===== streams.atmosphere ====="
cat streams.atmosphere
echo "===== run_hdiag_var_g2.yaml ====="
cat run_hdiag_var_g2.yaml
echo "================================="

mpirun -np ${{NP}} {exedir}/mpasjedi_error_covariance_toolbox.x ./run_hdiag_var_g2.yaml ./run_hdiag_var_g2.runlog
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bg-idate", type=parse_date, required=True,
                    help="idate da rodada PREV_MPAS que fornece o background e o namelist.atmosphere "
                         "de referencia -- history no proprio instante inicial (fhr=0) (YYYYMMDDHH)")
    p.add_argument("--nmembers", type=int, default=None,
                    help="Numero de amostras esperado em samples/. Se omitido, detecta "
                         "automaticamente pela contagem real; se passado, exige contagem exata.")
    p.add_argument("--ntasks", type=int, default=NTASKS)
    p.add_argument("--res", default=RES)
    p.add_argument("--sample-prefix", default=SAMPLE_PREFIX)
    p.add_argument("--pbs-queue", default=PBS_QUEUE)
    p.add_argument("--pbs-walltime", default=PBS_WALLTIME)
    p.add_argument("--pbs-jobname", default=PBS_JOBNAME)
    p.add_argument("--dir-genb", default=DIR_GENB)
    p.add_argument("--dir-prev", default=DIR_PREV)
    p.add_argument("--buildroot", default=BUILDROOT)
    p.add_argument("--bundlecode", default=BUNDLECODE)
    p.add_argument("--graph-file", default=GRAPH_FILE)
    p.add_argument("--invariant-file", default=INVARIANT_FILE)
    p.add_argument("--spack-lmod-init", default=SPACK_LMOD_INIT)
    p.add_argument("--spack-env-script", default=SPACK_ENV_SCRIPT)
    p.add_argument("--no-submit", action="store_true",
                    help="So prepara o diretorio/YAML/PBS, nao roda qsub (para inspecionar antes)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    exedir = f"{args.buildroot}/bin"
    physfilesdir = f"{args.buildroot}/_deps/mpas_data-src/atmosphere/physics_wrf/files"
    jedi_testinput_dir = Path(args.bundlecode) / "mpas-jedi" / "test" / "testinput"
    jedi_namelist_dir = jedi_testinput_dir / "namelists"

    dir_proc = Path(args.dir_genb) / "proc"
    dir_samples = dir_proc / "samples"
    dir_hdiag_var = dir_proc / "HDIAG_VAR"
    workdir = dir_hdiag_var / "vargroup2"

    date_yaml = f"{args.bg_idate:%Y-%m-%dT%H:%M:%SZ}"
    date_file = f"{args.bg_idate:%Y-%m-%d_%H}.00.00"

    bg_file = Path(args.dir_prev) / f"{args.bg_idate:%Y%m%d%H}" / f"history.{date_file}.nc"
    namelist_source = Path(args.dir_prev) / f"{args.bg_idate:%Y%m%d%H}" / "namelist.atmosphere"

    nsamp = len(list(dir_samples.glob(f"{args.sample_prefix}_*.nc"))) if dir_samples.is_dir() else 0
    if args.nmembers is None:
        args.nmembers = nsamp
        print(f"--nmembers nao informado: detectado automaticamente = {nsamp} amostra(s) em {dir_samples}")
    elif nsamp != args.nmembers:
        sys.exit(f"ERRO: numero de samples ({nsamp}) diferente de --nmembers ({args.nmembers})")

    print("=" * 47)
    print("2b) RUN HDIAG_VAR -- vargroup2 (hidrometeoros)")
    print("=" * 47)
    for label, val in [
        ("WORKDIR", workdir), ("DIR_SAMPLES", dir_samples), ("EXEDIR", exedir),
        ("NMEMBERS", args.nmembers), ("BG_FILE", bg_file), ("NAMELIST_SOURCE", namelist_source),
    ]:
        print(f"{label:16s}= {val}")
    print()

    # ---- checagens basicas ----
    required = [Path(exedir) / "mpasjedi_error_covariance_toolbox.x",
                Path(args.graph_file), Path(args.invariant_file), bg_file, namelist_source]
    for f in required:
        if not f.exists():
            sys.exit(f"ERRO: arquivo nao encontrado: {f}")

    if args.nmembers < 2:
        sys.exit(f"ERRO: poucos membros em {dir_samples} (NMEMBERS={args.nmembers})")

    # ---- checagem de hidrometeoros: nao-erro, so pulo gracioso ----
    print("Checando presenca dos hidrometeoros no primeiro sample e no background...")
    first_sample = dir_samples / f"{args.sample_prefix}_001.nc"
    missing_sample = has_vars(first_sample, HYDROMETEOR_VARS) if first_sample.exists() else HYDROMETEOR_VARS
    missing_bg = has_vars(bg_file, HYDROMETEOR_VARS)
    if missing_sample or missing_bg:
        print()
        print("Hidrometeoros AUSENTES -- script 2b pulado (nao e erro).")
        if missing_sample:
            print(f"  Faltando em {first_sample}: {', '.join(missing_sample)}")
        if missing_bg:
            print(f"  Faltando em {bg_file}: {', '.join(missing_bg)}")
        print("  Para ativar: rode prep/4_add_variables.py com --with-hydrometeors "
              "para este experimento e gere as amostras novamente antes deste script.")
        return
    print("OK: hidrometeoros encontrados nos arquivos de entrada.")
    print()

    # ---- preparacao de diretorio ----
    workdir.mkdir(parents=True, exist_ok=True)

    # limpeza de uma rodada anterior (mesmo diretorio pode ser reusado entre experimentos)
    stale_patterns = [
        f"x1.{args.res}.invariant.nc", f"x1.{args.res}.graph.info.part.{args.ntasks}",
        f"bg.{date_file}.nc", f"templateFields.{args.res}.nc",
        "background.nc", "control.nc", "ensemble.nc", "analysis.nc", "output.nc", "diagnostics.nc",
        "streams.atmosphere", "namelist.atmosphere", "namelist.atmosphere.source",
        "geovars.yaml", "keptvars.yaml", "run_hdiag_var_g2.yaml", "run_hdiag_var_g2.pbs",
        "hdiag_g2_job.out", "job_id.txt",
    ]
    stale_globs = ["stream_list.atmosphere.*", "run_hdiag_var_g2.runlog*",
                   "log.atmosphere.*", "mpas.stddev.nc", "mpas.cor_rh.nc", "mpas.cor_rv.nc",
                   "mpas_*.nc"] + PHYSICS_TABLE_FILES
    for name in stale_patterns:
        f = workdir / name
        if f.is_symlink() or f.exists():
            f.unlink()
    for pattern in stale_globs:
        for f in workdir.glob(pattern):
            f.unlink()

    # ---- links principais ----
    link(Path(args.graph_file), workdir / f"x1.{args.res}.graph.info.part.{args.ntasks}")
    link(Path(args.invariant_file), workdir / f"x1.{args.res}.invariant.nc")
    link(bg_file, workdir / f"bg.{date_file}.nc")
    link(bg_file, workdir / f"templateFields.{args.res}.nc")
    link(bg_file, workdir / "background.nc")
    link(bg_file, workdir / "control.nc")
    link(bg_file, workdir / "ensemble.nc")

    # ---- namelist.atmosphere: copiado da rodada real + bloco &assimilation ----
    (workdir / "namelist.atmosphere.source").write_text(namelist_source.read_text())
    patched = patch_assimilation_block(namelist_source.read_text())
    (workdir / "namelist.atmosphere").write_text(patched)

    # ---- streams.atmosphere: template proprio deste script ----
    (workdir / "streams.atmosphere").write_text(build_streams(args.res))

    # ---- arquivos auxiliares vindos do bundle (stream_list.*, geovars.yaml) ----
    if jedi_namelist_dir.is_dir():
        for sl in ("background", "control", "ensemble", "analysis"):
            src = jedi_namelist_dir / f"stream_list.atmosphere.{sl}"
            if src.is_file():
                link(src, workdir / src.name)
        geovars_src = jedi_namelist_dir / "geovars.yaml"
        if geovars_src.is_file():
            link(geovars_src, workdir / "geovars.yaml")
    else:
        print(f"AVISO: {jedi_namelist_dir} nao encontrado -- stream_list.atmosphere.* e "
              f"geovars.yaml nao foram linkados (ajuste --bundlecode se necessario).")

    (workdir / "keptvars.yaml").write_text(KEPTVARS_YAML)

    # ---- tabelas fisicas ----
    for f in PHYSICS_TABLE_FILES:
        src = Path(physfilesdir) / f
        if src.is_file():
            link(src, workdir / f)

    # ---- YAML e PBS ----
    (workdir / "run_hdiag_var_g2.yaml").write_text(
        build_hdiag_g2_yaml(date_yaml, date_file, str(dir_samples), args.sample_prefix, args.nmembers)
    )
    pbs_path = workdir / "run_hdiag_var_g2.pbs"
    pbs_path.write_text(
        build_pbs_script(str(workdir), args.pbs_queue, args.ntasks, args.pbs_walltime, args.pbs_jobname,
                          args.spack_lmod_init, args.spack_env_script, exedir)
    )
    pbs_path.chmod(0o755)

    print()
    print("=" * 47)
    print("Diretorio de treino preparado em:", workdir)
    print("=" * 47)

    if args.no_submit:
        print("(--no-submit ativo: PBS nao foi submetido)")
        return

    print("Submetendo HDIAG_VAR vargroup2 (hidrometeoros)...")
    result = subprocess.run(["qsub", "run_hdiag_var_g2.pbs"], cwd=workdir, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ERRO ao submeter qsub: {result.stderr}")
    jobid = result.stdout.strip()
    (workdir / "job_id.txt").write_text(jobid + "\n")
    print(f"JOBID = {jobid}")
    print(f"Monitorar: qstat {jobid}")
    print(f"Log: {workdir}/hdiag_g2_job.out")
    print(f"Log: {workdir}/run_hdiag_var_g2.runlog")


if __name__ == "__main__":
    main()
