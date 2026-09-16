# B_static_python -- Processo B (GEN_B/JEDI) em Python

Porte em Python do processo de geração da matriz de covariância do erro de
background **B estática** usada no MPAS-JEDI/SABER (framework JEDI de
assimilação de dados), originalmente implementado em uma cadeia de scripts
bash (`GEN_B/*.bash`, produção no cluster JACI). O método é o **NMC**
(diferença entre duas previsões de alcances distintos válidas no mesmo
instante -- ver `docs/metodo_nmc_diferenca_previsoes.pdf`), e a calibração
da B em si (VBAL, HDIAG_VAR, NICAS) é feita pelos binários reais do
MPAS-JEDI/SABER via MPI/PBS; os scripts deste repositório **orquestram**
essa cadeia (geração de namelist/streams/YAML, submissão de jobs, checagem
de saídas), sem reimplementar o motor numérico.

## Visão geral do fluxo

```
prep/run_prep_pipeline.py          (pré-processamento: amostras cruas -> PTB)
        |
        v
run_training_pipeline.py           (treino da B: PTB -> VBAL -> HDIAG -> NICAS -> B)
        |
        +-- 5_SO.py                (diagnóstico: teste single-obs)
        +-- 6_dirac.py             (diagnóstico: teste dirac)
```

Cada um dos dois runners (`prep/run_prep_pipeline.py` e
`run_training_pipeline.py`) é a **única fonte de configuração** da sua
etapa: período do experimento, malha, diretórios, número de tasks e o
toggle de hidrometeoros ficam declarados em um único bloco `CONFIGURACAO`
no topo do arquivo e são repassados explicitamente para cada script filho
(nada é redefinido/duplicado em outro lugar). Editar um valor lá propaga
para toda a cadeia; os valores também podem ser sobrescritos pontualmente
via linha de comando (`--help` em qualquer um dos dois runners).

## Estrutura do repositório

```
NEW_GEN_B/
├── prep/                             Pré-processamento (gera as amostras PTB)
│   ├── run_prep_pipeline.py          Runner único do pré-processamento
│   ├── 1_generate_ESMF_weights.py    Pesos de interpolação MPAS <-> lat/lon (NCL/ESMF, 1x por malha)
│   ├── 3_convert_uv_to_psichi.py     uReconstructZonal/Meridional -> stream_function/velocity_potential
│   ├── 4_add_variables.py            + temperature/spechum/surface_pressure/relhum (e hidrometeoros, opcional)
│   ├── 5_ncdiff.py                   PTB_f48mf24.nc = FULL_f48.nc - FULL_f24.nc (método NMC)
│   └── spherepack_uv2sfvp.py         Reimplementação numpy do NCL uv2sfvpf (engenharia reversa do SPHEREPACK)
│
├── 0_link_samples.py                 Numera/linka as amostras PTB do período pedido (fonte canônica de DIR_GENB)
├── 1_run_vbal.py                     Calibra BUMP_VerticalBalance (VBAL)
├── 2a_run_hdiag_var.py               Calibra HDIAG_VAR / vargroup1 (5 variáveis: psi, chi, T, q, ps)
├── 2b_run_hdiag_var_hydrometeors.py  Calibra HDIAG_VAR / vargroup2 (hidrometeoros qc/qi/qr/qs/qg, opcional)
├── 2c_modify_diagnostics.py          Mescla diagnósticos vargroup1+2 e aplica ajustes de sintonia
├── 3_run_nicas_split.py              Calibra NICAS por variável (localização)
├── 4_merge_nicas.py                  Mescla as saídas do NICAS (por variável) em um arquivo por rank
├── 5_SO.py                           Teste Single-Obs (3DVar com uma pseudo-observação)
├── 6_dirac.py                        Teste Dirac (resposta espacial da B a um impulso)
├── mpas_common.py                    Blocos de configuração MPAS/JEDI compartilhados (geometria, streams, etc.)
├── run_training_pipeline.py          Runner único do treino (orquestra 0 -> 1/2b -> 2a -> 2c -> 3 -> 4 -> 5/6)
└── docs/
    └── metodo_nmc_diferenca_previsoes.{tex,pdf}   Descrição do método NMC usado
```

## Requisitos

- **Python 3** com `netCDF4`, `numpy`, `scipy`:
  ```
  pip install netCDF4 numpy scipy
  ```
  Checado automaticamente no início da execução de cada runner.
- **Ambiente JACI**: os módulos `ncl/6.2.2` e `esmf/8.8.0-cray-turin-par`
  (usados só em `prep/1_generate_ESMF_weights.py`) e os binários reais do
  MPAS-JEDI/SABER (`mpasjedi_error_covariance_toolbox.x`,
  `mpasjedi_variational.x`), carregados via o script de ambiente
  configurado em `ENV_SCRIPT` (bloco `CONFIGURACAO` de
  `prep/run_prep_pipeline.py`).
- Fila **PBS** (`qsub`/`qstat`) no cluster -- os runners submetem jobs e
  fazem *polling* até a conclusão antes de seguir para a etapa seguinte.

## Uso

### 1. Pré-processamento (`prep/`)

```bash
python3 prep/run_prep_pipeline.py                    # usa a configuração do bloco CONFIGURACAO
python3 prep/run_prep_pipeline.py --skip-weights      # pesos ESMF já existem
python3 prep/run_prep_pipeline.py --idate-start 2025122900 --idate-end 2025123100
```

Gera, para cada data de inicialização no período pedido, `PTB_f48mf24.nc`
(diferença NMC entre a previsão de 48h e a de 24h válidas no mesmo
instante) em `output/<vdate>/`.

### 2. Treino da B (raiz do repositório)

```bash
python3 run_training_pipeline.py
python3 run_training_pipeline.py --bg-idate 2025122900 --analysis-date 2025123100 \
    --vdate-start 2025122900 --vdate-end 2026013000
python3 run_training_pipeline.py --with-hydrometeors
python3 run_training_pipeline.py --skip-so --skip-dirac   # só a B, sem os testes de diagnóstico
```

Ao contrário do runner de pré-processamento, as etapas de treino não
calibram nada no próprio processo do runner -- elas **geram a
configuração e submetem job(s) PBS**; o runner detecta os `job_id*.txt`
novos escritos por cada etapa e fica esperando (`qstat -f`) até todos
terminarem, conferindo os arquivos de saída esperados antes de seguir.

A árvore de dependência real não é uma corrente única: `2b` (hidrometeoros)
só depende das amostras cruas e roda em paralelo com `1` (VBAL); `5_SO` e
`6_dirac` só dependem do NICAS mesclado (etapa `4`) e são submetidos e
esperados juntos.

Cada script também pode ser rodado individualmente -- ver o cabeçalho de
cada arquivo para as opções de linha de comando.

## Cálculo de psi/chi: núcleo reimplementado do zero em Python

A produção original obtinha `stream_function`/`velocity_potential` (psi/chi)
a partir do vento (`uReconstructZonal`/`uReconstructMeridional`) chamando o
`uv2sfvpf` do **NCL**, que por sua vez delega ao **SPHEREPACK 3.1** (Fortran).
Em `prep/spherepack_uv2sfvp.py` esse cálculo foi refeito do zero em
**numpy puro**, usado por `prep/3_convert_uv_to_psichi.py` -- eliminando a
dependência de NCL/ESMF em tempo de execução do restante da cadeia de
pré-processamento (que passa a precisar deles só na etapa 1, geração dos
pesos ESMF).

Não é uma tradução linha a linha: é uma reimplementação por **engenharia
reversa** das fórmulas-fonte, a partir do próprio código-fonte do NCL
(https://github.com/NCAR/ncl), especificamente do SPHEREPACK 3.1 embutido
nele em `external/sphere3.1_dp/`:

- **`sfvpec.f`** -- fórmula de escala que converte os coeficientes
  harmônicos vetoriais (`br,bi,cr,ci`) em coeficientes espectrais de sf/vp:
  `sf_coef(m,n) = -FNN(n)*cr(m,n)`, `vp_coef(m,n) = +FNN(n)*br(m,n)`, com
  `FNN(n) = 1/sqrt(n(n+1))`.
- **`vhaec.f`/`vhsec.f`** -- definição de `pbar`/`vbar`/`wbar` (funções
  associadas de Legendre normalizadas, e suas relações de recorrência)
  usadas na análise/síntese harmônica vetorial (vento -> coeficientes
  espectrais).
- **`shsec.f`** -- síntese escalar usada para reconstruir sf/vp na grade a
  partir dos coeficientes espectrais reescalados.
- **`geo2math.f`** -- conversão entre a convenção geofísica (latitude
  crescente Sul->Norte) e a convenção matemática (colatitude) usada
  internamente pelo SPHEREPACK.

**Diferença deliberada** em relação ao algoritmo Fortran original: a etapa
de análise (vento -> coeficientes `br,bi,cr,ci`) aqui é feita por mínimos
quadrados por número de onda zonal `m`, invertendo a mesma fórmula de
síntese exata do `vhsec.f`, em vez de reproduzir a quadratura específica de
grade "ec" do SPHEREPACK -- garante autoconsistência (síntese seguida de
análise reproduz o original) sem depender da rotina de quadratura interna
do SPHEREPACK.

**Validação empírica**: como o SPHEREPACK opera na esfera unitária, o
`uv2sfvpf` do NCL devolve sf/vp já escalados por um raio esférico "padrão"
usado internamente, diferente do raio real do MPAS (6371229.0 m). Esse
raio (`NCL_SPHERE_RADIUS_M = 6371220.0` em `spherepack_uv2sfvp.py`) foi
obtido por regressão contra a saída real do NCL para o mesmo campo
(`PTB_f48mf24`, produção `GEN_B/proc`): slope ajustado 6371220.04,
intercepto ~0, resíduo relativo de 1.2--1.6e-4 após a correção --
confirmando que a reimplementação bate com o `uv2sfvpf` original dentro da
precisão numérica esperada.

## Convenções importantes

- **Fonte canônica de diretórios**: `DIR_GENB` é definido uma única vez em
  `0_link_samples.py` e importado por todos os demais scripts de treino;
  `ENV_SCRIPT`/`DIR_PREV`/`OUTPUT_DIR` vêm de
  `prep/run_prep_pipeline.py`. Trocar de ambiente ou de área de
  experimento é uma edição em um único lugar.
- **Hidrometeoros**: um único toggle por pipeline
  (`WITH_HYDROMETEORS`/`--with-hydrometeors` em
  `prep/run_prep_pipeline.py` e em `run_training_pipeline.py`, mesmo nome
  e princípio nos dois) liga qc/qi/qr/qs/qg em toda a cadeia. Desligado
  (default), o comportamento é idêntico ao da produção atual (só as 5
  variáveis do grupo 1: psi, chi, T, q, ps).
- **Auto-detecção, nunca hardcode**: número de membros do ensemble e
  número de ranks/cores usados nas calibrações BUMP (VBAL/NICAS) são
  sempre detectados a partir dos arquivos de fato presentes em disco
  (`mpas_common.detect_bump_pad`), nunca exigidos manualmente entre
  scripts -- uma rodada com 32/64/128/512 ranks ou 2/4/32 membros funciona
  sem editar nada.

## Origem / histórico do porte

Port dos scripts bash de produção (`GEN_B/*.bash`) para Python, preservando
o comportamento numérico (os binários MPAS-JEDI/SABER continuam sendo
chamados via MPI/PBS exatamente como antes) e eliminando duplicação de
configuração entre etapas. Durante o porte foram encontradas e corrigidas
algumas inconsistências do bash original (documentadas no cabeçalho de
cada script correspondente), entre elas:

- `2c_modify_diagnostics.bash` dependia de um `etc_modify_var.bash` que não
  existia mais em nenhuma cópia de produção acessível, e o
  `etc_modify_cor.bash` de produção tinha perdido o trecho que escalava os
  comprimentos de correlação dos hidrometeoros.
- `6_dirac.bash` conferia nomes de arquivo com 128 ranks hardcoded, embora
  o default de `--ntasks` em `1_run_vbal.py`/`3_run_nicas_split.py` seja 64
  -- corrigido com auto-detecção do número de ranks pelos nomes reais dos
  arquivos.
- `merge_nicas.py` de produção tinha caminhos absolutos hardcoded como
  constantes de módulo -- substituído por `DIR_GENB` (fonte canônica) e
  argumentos explícitos.
