"""Blocos de configuracao MPAS/JEDI compartilhados entre os scripts de
treino da B (1_run_vbal, 1b, 2a, 2b, 2c, 3, ...): namelist.atmosphere,
streams.atmosphere, stream_list.*, e o conjunto de links de arquivos
estaticos (grade, invariante, init, background, tabelas de fisica).

Fatorado para um so lugar depois que a mesma sequencia de ~150 linhas
apareceu identica nos scripts 1_run_vbal e 2a_run_hdiag_var -- evita o
mesmo tipo de divergencia ja visto antes com DIR_WORK/DIR_GENB duplicados
em varios arquivos (cada copia podia ficar desatualizada em relacao as
outras). Qualquer script que precise de um diretorio de trabalho
MPAS-JEDI completo (VBAL, HDIAG, NICAS, SO, dirac, ...) importa
`prepare_mpas_geometry` daqui em vez de regenerar os templates.
"""

import re
import sys
from pathlib import Path

# Nome padrao dos arquivos "locais" do BUMP, um por rank do MPI job que
# calibrou (VBAL/NICAS): mpas_<vbal|nicas>_local_<PAD>-<RANK>.nc, onde
# PAD = total de ranks (6 digitos) e RANK = indice do rank (6 digitos).
LOCAL_FILE_RE = re.compile(r"_(\d{6})-(\d{6})\.nc$")


def detect_bump_pad(directory: Path, prefix: str) -> str:
    """Descobre com quantos ranks (PAD, ex: '000064') um diretorio de saida
    do BUMP foi calibrado, olhando os nomes reais dos arquivos
    '<prefix>_<PAD>-<RANK>.nc' presentes -- em vez de exigir que o usuario
    informe esse numero (que pode ser 32/64/128/512/... dependendo de
    quantos cores a rodada usou, e so existe nos nomes dos arquivos).

    Levanta erro claro se nao encontrar nenhum arquivo, ou se encontrar
    PADs inconsistentes entre si (sinal de mistura de rodadas diferentes
    no mesmo diretorio).
    """
    directory = Path(directory)
    pads = set()
    for f in directory.glob(f"{prefix}_*-*.nc"):
        m = LOCAL_FILE_RE.search(f.name)
        if m:
            pads.add(m.group(1))
    if not pads:
        sys.exit(f"ERRO: nenhum arquivo '{prefix}_<PAD>-<RANK>.nc' encontrado em {directory} "
                  f"-- nao foi possivel detectar automaticamente com quantos ranks a calibracao "
                  f"rodou. Rode o script de calibracao correspondente antes, ou passe o numero "
                  f"de ranks explicitamente se o nome do arquivo fugir do padrao.")
    if len(pads) > 1:
        sys.exit(f"ERRO: {directory} tem arquivos '{prefix}_*' com PADs diferentes "
                  f"({sorted(pads)}) -- parece mistura de mais de uma rodada de calibracao "
                  f"no mesmo diretorio. Limpe o diretorio e recalibre com um numero de ranks so.")
    return pads.pop()


PHYSICS_TABLE_FILES = [
    "GENPARM.TBL", "LANDUSE.TBL", "SOILPARM.TBL", "VEGPARM.TBL",
    "COMPATIBILITY", "VERSION", "CAM_ABS_DATA.DBL", "CAM_AEROPT_DATA.DBL",
    "OZONE_DAT.TBL", "OZONE_LAT.TBL", "OZONE_PLEV.TBL",
    "RRTMG_LW_DATA", "RRTMG_LW_DATA.DBL", "RRTMG_SW_DATA", "RRTMG_SW_DATA.DBL",
]

STREAM_LIST_VARS = "spechum\nstream_function\nsurface_pressure\ntemperature\nvelocity_potential\n"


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

<immutable_stream name="input"
                  type="input"
                  precision="single"
                  io_type="pnetcdf,cdf5"
                  filename_template="x1.{res}.init.nc"
                  input_interval="initial_only" />

<immutable_stream name="invariant"
                  type="input"
                  precision="single"
                  io_type="pnetcdf,cdf5"
                  filename_template="x1.{res}.invariant.nc"
                  input_interval="initial_only" />

<immutable_stream name="da_state"
                  type="output"
                  precision="single"
                  io_type="pnetcdf,cdf5"
                  filename_template="mpasout.$Y-$M-$D_$h.$m.$s.nc"
                  clobber_mode="overwrite"
                  output_interval="0_01:00:00" />

<stream name="background"
        type="input;output"
        precision="single"
        io_type="pnetcdf,cdf5"
        filename_template="background.nc"
        input_interval="initial_only"
        output_interval="0_01:00:00"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.background"/>
</stream>

<stream name="analysis"
        type="output"
        precision="single"
        io_type="pnetcdf,cdf5"
        filename_template="analysis.nc"
        output_interval="0_01:00:00"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.analysis"/>
</stream>

<stream name="control"
        type="input;output"
        precision="single"
        io_type="pnetcdf,cdf5"
        filename_template="control.nc"
        input_interval="initial_only"
        output_interval="0_01:00:00"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.control"/>
</stream>

<stream name="ensemble"
        type="input;output"
        precision="single"
        io_type="pnetcdf,cdf5"
        filename_template="ensemble.nc"
        input_interval="initial_only"
        output_interval="0_01:00:00"
        clobber_mode="overwrite">
        <file name="stream_list.atmosphere.ensemble"/>
</stream>

</streams>
"""


def prepare_mpas_geometry(workdir: Path, *, invariant_file: Path, graph_file: Path,
                           init_file: Path, bg_file: Path, res: str, ntasks: int,
                           date_file: str, namelist_date: str,
                           jedi_test_build_dir: Path, physfilesdir: Path,
                           stream_list_content: str = STREAM_LIST_VARS,
                           link_test_build_stream_lists: bool = True) -> None:
    """Monta, dentro de `workdir`: links principais (invariante, grade, init,
    background sob varios aliases), namelist.atmosphere, streams.atmosphere,
    stream_list.atmosphere.*, geovars/keptvars.yaml e tabelas de fisica.

    Identico ao bloco que os scripts bash 1_run_vbal e 2a_run_hdiag_var (e
    os seguintes) repetiam byte a byte.

    `stream_list_content`/`link_test_build_stream_lists`: 3_run_nicas_split
    usa um conteudo diferente (so o nome de UMA variavel por vez, nao o
    bloco das 5) e nao faz o link a partir de jedi_test_build_dir/stream_list*
    -- so escreve o conteudo customizado direto nos 4 arquivos.
    """
    workdir = Path(workdir)
    invariant_file, graph_file, init_file, bg_file = map(Path, (invariant_file, graph_file, init_file, bg_file))
    jedi_test_build_dir, physfilesdir = Path(jedi_test_build_dir), Path(physfilesdir)

    link(invariant_file, workdir / f"x1.{res}.invariant.nc")
    link(graph_file, workdir / f"x1.{res}.graph.info.part.{ntasks}")
    link(init_file, workdir / f"x1.{res}.init.nc")
    link(bg_file, workdir / f"bg.{date_file}.nc")
    link(bg_file, workdir / f"templateFields.{res}.nc")
    link(bg_file, workdir / "background.nc")
    link(bg_file, workdir / "control.nc")
    link(bg_file, workdir / "ensemble.nc")

    (workdir / "namelist.atmosphere").write_text(build_namelist(res, namelist_date))
    (workdir / "streams.atmosphere").write_text(build_streams(res))

    for sl in ("background", "control", "ensemble", "analysis"):
        (workdir / f"stream_list.atmosphere.{sl}").write_text(stream_list_content)

    if link_test_build_stream_lists:
        if jedi_test_build_dir.is_dir():
            for f in jedi_test_build_dir.glob("stream_list*"):
                link(f, workdir / f.name)
        # sobrescrever stream_list.atmosphere.control como no tutorial (mesma ordem do bash original)
        (workdir / "stream_list.atmosphere.control").write_text(stream_list_content)

    for name in ("geovars.yaml", "keptvars.yaml"):
        src = jedi_test_build_dir / name
        if src.is_file():
            link(src, workdir / name)

    for f in PHYSICS_TABLE_FILES:
        src = physfilesdir / f
        if src.is_file():
            link(src, workdir / f)
