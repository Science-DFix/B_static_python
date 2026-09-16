"""Reimplementacao direta (numpy puro) do NCL uv2sfvpf, a partir da engenharia
reversa do SPHEREPACK 3.1 (external/sphere3.1_dp/{sfvpec,vhaec,vhsec,shsec,geo2math}.f
no codigo-fonte do NCL, https://github.com/NCAR/ncl).

Formulas fonte (nomenclatura do SPHEREPACK, theta = colatitude, phi = longitude leste):

  pbar(m,n,theta) = sqrt((2n+1)(n-m)!/(2(n+m)!)) * sin(theta)^m/(2^n n!)
                     * d^(n+m)/dx^(n+m) (x^2-1)^n ,  x = cos(theta)

  vbar(m,n,theta) = (1/sqrt(n(n+1))) * d[pbar(m,n,theta)]/dtheta
  wbar(m,n,theta) = (m/sin(theta)) * pbar(m,n,theta) / sqrt(n(n+1))

  (v,w) = analise harmonica vetorial (vhaec) -> coeficientes br,bi,cr,ci

  sf_coef(m,n) = -FNN(n) * cr(m,n) ;  vp_coef(m,n) = +FNN(n) * br(m,n)
  FNN(n) = 1/sqrt(n*(n+1))                                   [sfvpec.f]

  sf, vp = sintese escalar (shsec) desses coeficientes reescalados

Grade "fixed" (equally spaced, com polos): theta(i) = (i-1)*pi/(nlat-1),
phi(j) = (j-1)*2*pi/nlon. Convertida para/da convencao geofisica (latitude
ascendente Sul->Norte) via geo2math.f: v_math = -v_geo (invertido em latitude),
w_math = u_geo (so invertido em latitude); sf,vp voltam so invertidos.

A analise (v,w -> br,bi,cr,ci) aqui e feita por minimos quadrados por numero
de onda zonal m, invertendo a MESMA formula de sintese exata do vhsec.f --
nao reproduz o algoritmo interno exato do SPHEREPACK (que usa uma quadratura
especifica para grade "ec"), mas usa a MESMA base vbar/wbar, garantindo
autoconsistencia (sintese seguida de analise reproduz o original).
"""

import numpy as np

# SPHEREPACK opera na esfera unitaria (raio=1); uv2sfvpf do NCL devolve sf,vp
# ja escalados pelo raio "esferico" padrao usado internamente pelo ESMF/NCL
# (distinto do raio real do MPAS, 6371229.0 m -- daí o fator "ratio" aplicado
# depois nos scripts de producao). Confirmado empiricamente por regressao
# contra saida real do NCL (PTB_f48mf24, GEN_B/proc): slope = 6371220.04,
# intercepto ~0, residuo relativo ~1.2-1.6e-4 apos a correcao.
NCL_SPHERE_RADIUS_M = 6371220.0


def pbar_table(theta: np.ndarray, mmax: int, nmax: int) -> np.ndarray:
    """P[n, m, itheta] = pbar(m, n, theta), para 0<=m<=mmax, m<=n<=nmax."""
    ntheta = theta.shape[0]
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    P = np.zeros((nmax + 1, mmax + 1, ntheta))

    mmax_eff = min(mmax, nmax)
    P[0, 0, :] = np.sqrt(0.5)
    for m in range(1, mmax_eff + 1):
        P[m, m, :] = np.sqrt((2.0 * m + 1.0) / (2.0 * m)) * sin_t * P[m - 1, m - 1, :]

    for m in range(0, mmax_eff + 1):
        if m + 1 <= nmax:
            P[m + 1, m, :] = np.sqrt(2.0 * m + 3.0) * cos_t * P[m, m, :]
        for n in range(m + 2, nmax + 1):
            c1 = np.sqrt((2 * n + 1) * (2 * n - 1) / float((n - m) * (n + m)))
            c2 = np.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) /
                         float((2 * n - 3) * (n - m) * (n + m)))
            P[n, m, :] = c1 * cos_t * P[n - 1, m, :] - c2 * P[n - 2, m, :]
    return P


def pbar_signed(P: np.ndarray, n: int, m: int) -> np.ndarray:
    """pbar(m,n,theta) permitindo m=-1 (relacao pbar(n,-m) = (-1)^m pbar(n,m))."""
    if m >= 0:
        return P[n, m, :]
    return ((-1) ** (-m)) * P[n, -m, :]


def vbar_wbar_tables(theta: np.ndarray, mmax: int, nmax: int):
    """vbar[n,m,itheta], wbar[n,m,itheta] para 0<=m<=mmax, m<=n<=nmax."""
    P = pbar_table(theta, mmax + 1, nmax)
    sin_t = np.sin(theta)
    ntheta = theta.shape[0]

    vbar = np.zeros((nmax + 1, mmax + 1, ntheta))
    wbar = np.zeros((nmax + 1, mmax + 1, ntheta))

    for n in range(1, nmax + 1):
        norm = 2.0 * np.sqrt(n * (n + 1.0))
        for m in range(0, min(n, mmax) + 1):
            p_mm1 = pbar_signed(P, n, m - 1)
            p_mp1 = pbar_signed(P, n, m + 1) if (m + 1) <= (nmax + 1) else 0.0 * theta
            vbar[n, m, :] = (
                np.sqrt((n + m) * (n - m + 1.0)) * p_mm1
                - np.sqrt((n - m) * (n + m + 1.0)) * p_mp1
            ) / norm

            if n >= 1:
                pm_mm1 = pbar_signed(P, n - 1, m - 1) if n - 1 >= abs(m - 1) else 0.0 * theta
                pm_mp1 = pbar_signed(P, n - 1, m + 1) if n - 1 >= (m + 1) else 0.0 * theta
                wnorm = np.sqrt((2 * n + 1.0) / (2 * n - 1.0)) if n >= 1 else 0.0
                with np.errstate(invalid="ignore"):
                    wbar[n, m, :] = wnorm * (
                        np.sqrt(max((n + m) * (n + m - 1.0), 0.0)) * pm_mm1
                        + np.sqrt(max((n - m) * (n - m - 1.0), 0.0)) * pm_mp1
                    ) / norm
    return vbar, wbar


def _theta_grid(nlat: int) -> np.ndarray:
    return np.arange(nlat) * np.pi / (nlat - 1)


def _mmax_nmax(nlat: int, nlon: int):
    mmax = min(nlat, (nlon + 1) // 2) - 1
    nmax = nlat - 1
    return mmax, nmax


def scalar_synthesis(A: np.ndarray, B: np.ndarray, pbar: np.ndarray, nlon: int) -> np.ndarray:
    """g[l,i,j] a partir dos coeficientes A(n,m,l), B(n,m,l) e da base pbar[n,m,itheta].

    A,B tem shape (nmax+1, mmax+1, nlev) -- nlev niveis (verticais, por ex.)
    processados em lote, compartilhando a mesma base pbar. Formula (shsec.f):
      g = sum_n .5*pbar(0,n)*A(0,n)
        + sum_{m>=1} sum_n pbar(m,n)*(A(m,n)cos(m phi)-B(m,n)sin(m phi))
    """
    nmax_p1, mmax_p1, ntheta = pbar.shape
    mmax = mmax_p1 - 1
    nlev = A.shape[2]
    phi = np.arange(nlon) * 2.0 * np.pi / nlon

    Am = np.einsum("nmt,nml->mtl", pbar, A, optimize=True)
    Bm = np.einsum("nmt,nml->mtl", pbar, B, optimize=True)

    g = np.zeros((nlev, ntheta, nlon))
    g += 0.5 * Am[0].T[:, :, None]
    if mmax >= 1:
        m_arr = np.arange(1, mmax + 1)
        cosmphi = np.cos(np.outer(m_arr, phi))
        sinmphi = np.sin(np.outer(m_arr, phi))
        g += np.einsum("mtl,mp->ltp", Am[1:], cosmphi, optimize=True)
        g -= np.einsum("mtl,mp->ltp", Bm[1:], sinmphi, optimize=True)
    return g


def vector_synthesis(br, bi, cr, ci, vbar, wbar, nlon: int):
    """(v,w) math a partir de br,bi,cr,ci e das bases vbar,wbar[n,m,itheta]."""
    nmax_p1, mmax_p1, ntheta = vbar.shape
    mmax = mmax_p1 - 1
    phi = np.arange(nlon) * 2.0 * np.pi / nlon

    Vb = np.einsum("nmt,nm->mt", vbar, br)
    Vc = np.einsum("nmt,nm->mt", vbar, cr)
    Wb = np.einsum("nmt,nm->mt", wbar, bi)
    Wc = np.einsum("nmt,nm->mt", wbar, ci)
    Vbi = np.einsum("nmt,nm->mt", vbar, bi)
    Vci = np.einsum("nmt,nm->mt", vbar, ci)
    Wcr = np.einsum("nmt,nm->mt", wbar, cr)
    Wbr = np.einsum("nmt,nm->mt", wbar, br)

    v = 0.5 * Vb[0, :][:, None] * np.ones((ntheta, nlon))
    w = -0.5 * Vc[0, :][:, None] * np.ones((ntheta, nlon))

    if mmax >= 1:
        m_arr = np.arange(1, mmax + 1)
        cosmphi = np.cos(np.outer(m_arr, phi))
        sinmphi = np.sin(np.outer(m_arr, phi))

        coefV_cos = (Vb - Wc)[1:, :]
        coefV_sin = (Vbi + Wcr)[1:, :]
        v = v + coefV_cos.T @ cosmphi - coefV_sin.T @ sinmphi

        coefW_cos = (Vc + Wb)[1:, :]
        coefW_sin = (Vci - Wbr)[1:, :]
        w = w - coefW_cos.T @ cosmphi + coefW_sin.T @ sinmphi
    return v, w


def vector_analysis(v_math, w_math, vbar, wbar):
    """(v,w) math -> br,bi,cr,ci, por minimos quadrados por numero de onda m.

    v_math, w_math: shape (nlev, nlat, nlon) -- nlev niveis processados em
    lote. Os sistemas lineares (por m) sao construidos uma unica vez e
    resolvidos para todos os niveis simultaneamente (lstsq com multiplos
    lados direitos), reaproveitando a mesma fatoracao -- muito mais rapido
    que resolver nivel a nivel.

    Inverte a MESMA formula de sintese exata (vhsec.f), decompondo o sistema
    em dois blocos 2x2 desacoplados por m: {br,ci} <- {Vcos_m, Wsin_m} e
    {bi,cr} <- {Vsin_m, Wcos_m}.

    Retorna br,bi,cr,ci com shape (nmax+1, mmax+1, nlev).
    """
    nmax_p1, mmax_p1, ntheta = vbar.shape
    nmax, mmax = nmax_p1 - 1, mmax_p1 - 1
    nlev, nlat, nlon = v_math.shape

    cv = np.fft.rfft(v_math, axis=2) / nlon  # (nlev, nlat, nfreq)
    cw = np.fft.rfft(w_math, axis=2) / nlon
    nfreq = cv.shape[2]

    br = np.zeros((nmax + 1, mmax + 1, nlev))
    bi = np.zeros((nmax + 1, mmax + 1, nlev))
    cr = np.zeros((nmax + 1, mmax + 1, nlev))
    ci = np.zeros((nmax + 1, mmax + 1, nlev))

    V0 = cv[:, :, 0].real.T  # (nlat, nlev)
    W0 = cw[:, :, 0].real.T
    design0 = 0.5 * vbar[1:, 0, :].T
    br[1:, 0, :] = np.linalg.lstsq(design0, V0, rcond=None)[0]
    design0c = -0.5 * vbar[1:, 0, :].T
    cr[1:, 0, :] = np.linalg.lstsq(design0c, W0, rcond=None)[0]

    for m in range(1, mmax + 1):
        if m >= nfreq:
            break
        Vcos = 2.0 * cv[:, :, m].real.T  # (nlat, nlev)
        Vsin = -2.0 * cv[:, :, m].imag.T
        Wcos = 2.0 * cw[:, :, m].real.T
        Wsin = -2.0 * cw[:, :, m].imag.T

        vb = vbar[m:nmax + 1, m, :].T  # (ntheta, nn)
        wb = wbar[m:nmax + 1, m, :].T
        nn = nmax + 1 - m

        MA = np.zeros((2 * nlat, 2 * nn))
        MA[0:nlat, 0:nn] = vb
        MA[0:nlat, nn:2 * nn] = -wb
        MA[nlat:2 * nlat, 0:nn] = -wb
        MA[nlat:2 * nlat, nn:2 * nn] = vb
        rhsA = np.concatenate([Vcos, Wsin], axis=0)  # (2*nlat, nlev)
        solA = np.linalg.lstsq(MA, rhsA, rcond=None)[0]  # (2*nn, nlev)
        br[m:nmax + 1, m, :] = solA[0:nn, :]
        ci[m:nmax + 1, m, :] = solA[nn:2 * nn, :]

        MB = np.zeros((2 * nlat, 2 * nn))
        MB[0:nlat, 0:nn] = -vb
        MB[0:nlat, nn:2 * nn] = -wb
        MB[nlat:2 * nlat, 0:nn] = -wb
        MB[nlat:2 * nlat, nn:2 * nn] = -vb
        rhsB = np.concatenate([Vsin, Wcos], axis=0)
        solB = np.linalg.lstsq(MB, rhsB, rcond=None)[0]
        bi[m:nmax + 1, m, :] = solB[0:nn, :]
        cr[m:nmax + 1, m, :] = solB[nn:2 * nn, :]

    return br, bi, cr, ci


def _to_3d(arr: np.ndarray):
    """Garante um eixo de nivel (nlev,nlat,nlon); devolve (arr3d, era_2d)."""
    if arr.ndim == 2:
        return arr[None, :, :], True
    return arr, False


def _pair_to_3d(a: np.ndarray, b: np.ndarray):
    a3, sq = _to_3d(a)
    b3, _ = _to_3d(b)
    return a3, b3, sq


def sfvp_coeffs_from_vector_coeffs(br, bi, cr, ci):
    """sfvpec.f: A_sf=-FNN(n)*cr, B_sf=-FNN(n)*ci, A_vp=+FNN(n)*br, B_vp=+FNN(n)*bi.

    br,bi,cr,ci: shape (nmax+1, mmax+1, nlev).
    """
    nmax = br.shape[0] - 1
    FNN = np.zeros(nmax + 1)
    for n in range(1, nmax + 1):
        FNN[n] = 1.0 / np.sqrt(n * (n + 1.0))
    FNN = FNN[:, None, None]
    A_sf = -FNN * cr
    B_sf = -FNN * ci
    A_vp = FNN * br
    B_vp = FNN * bi
    return A_sf, B_sf, A_vp, B_vp


def geo2mathv(u_geo: np.ndarray, v_geo: np.ndarray):
    """geo2math.f/DGEO2MATHV, caso ig=0 (latitude ascendente Sul->Norte).

    u_geo, v_geo: shape (nlev, nlat, nlon); latitude e o eixo -2.
    """
    u_geo, v_geo, sq = _pair_to_3d(u_geo, v_geo)
    v_math = -v_geo[:, ::-1, :]
    w_math = u_geo[:, ::-1, :]
    return (v_math[0], w_math[0]) if sq else (v_math, w_math)


def math2geov(v_math: np.ndarray, w_math: np.ndarray):
    v_math, w_math, sq = _pair_to_3d(v_math, w_math)
    v_geo = -v_math[:, ::-1, :]
    u_geo = w_math[:, ::-1, :]
    return (u_geo[0], v_geo[0]) if sq else (u_geo, v_geo)


def math2geos(sm: np.ndarray) -> np.ndarray:
    sm3, sq = _to_3d(sm)
    out = sm3[:, ::-1, :]
    return out[0] if sq else out


class UV2SFVPBasis:
    """Base espectral (pbar,vbar,wbar) para uma grade (nlat,nlon) fixa.

    So depende da geometria da grade -- calcule uma vez e reaproveite entre
    varias chamadas de uv2sfvp() na MESMA grade (ex: varias datas/niveis),
    em vez de recalcular a base a cada chamada.
    """

    def __init__(self, nlat: int, nlon: int):
        self.nlat = nlat
        self.nlon = nlon
        self.mmax, self.nmax = _mmax_nmax(nlat, nlon)
        theta = _theta_grid(nlat)
        self.vbar, self.wbar = vbar_wbar_tables(theta, self.mmax, self.nmax)
        self.pbar = pbar_table(theta, self.mmax, self.nmax)


def build_basis(nlat: int, nlon: int) -> UV2SFVPBasis:
    return UV2SFVPBasis(nlat, nlon)


def uv2sfvp(u_geo: np.ndarray, v_geo: np.ndarray, basis: "UV2SFVPBasis | None" = None):
    """Equivalente do NCL uv2sfvpf: (u,v) -> (sf, vp).

    u_geo, v_geo: shape (nlev, nlat, nlon), latitude ascendente Sul->Norte
    (nlev pode ser 1 para um unico nivel/campo 2D). Todos os niveis
    compartilham a mesma base espectral e sao resolvidos em lote.

    basis: UV2SFVPBasis pre-calculada (build_basis) para a mesma (nlat,nlon)
    -- reaproveite entre chamadas repetidas (varias datas/arquivos) na
    mesma grade para evitar recalcular pbar/vbar/wbar toda vez.
    """
    u_geo, v_geo, squeeze = _pair_to_3d(u_geo, v_geo)
    nlev, nlat, nlon = u_geo.shape

    if basis is None:
        basis = build_basis(nlat, nlon)
    elif basis.nlat != nlat or basis.nlon != nlon:
        raise ValueError(
            f"basis e para grade ({basis.nlat},{basis.nlon}), dados sao ({nlat},{nlon})"
        )

    v_math, w_math = geo2mathv(u_geo, v_geo)

    br, bi, cr, ci = vector_analysis(v_math, w_math, basis.vbar, basis.wbar)

    A_sf, B_sf, A_vp, B_vp = sfvp_coeffs_from_vector_coeffs(br, bi, cr, ci)

    sf_math = scalar_synthesis(A_sf, B_sf, basis.pbar, nlon)
    vp_math = scalar_synthesis(A_vp, B_vp, basis.pbar, nlon)

    sf_geo = math2geos(sf_math) * NCL_SPHERE_RADIUS_M
    vp_geo = math2geos(vp_math) * NCL_SPHERE_RADIUS_M

    if squeeze:
        return sf_geo[0], vp_geo[0]
    return sf_geo, vp_geo
