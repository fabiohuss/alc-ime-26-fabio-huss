import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def _projetar_para_3d(v, u1, u2, proj, v_linha):
  """
    Converte os vetores n-dimensionais para coordenadas 3D preservando
    normas e ângulos (isometria no subespaço span{u1, u2, v} quando n > 3).
    """
  n = v.shape[0]
  vetores = [v.ravel(), u1.ravel(), u2.ravel(), proj.ravel(), v_linha.ravel()]

  if n == 3:
    return vetores, ("x", "y", "z")

  if n == 2:
    return [np.append(vec, 0.0) for vec in vetores], ("x", "y", "z = 0")

  # Para n > 3: base ortonormal Q3 do subespaço gerado por {u1, u2, v}
  B = np.hstack((u1, u2, v))
  Q3, _ = np.linalg.qr(B, mode="reduced")
  coords_3d = []
  for vec in [v, u1, u2, proj, v_linha]:
    c = (Q3.T @ vec).ravel()
    if c.size < 3:
      c = np.pad(c, (0, 3 - c.size))
    coords_3d.append(c)

  return coords_3d, ("e1 (subespaço)", "e2 (subespaço)", "e3 (subespaço)")


def plotar_espelhamento(v, u1, u2, proj, v_linha, salvar_em=None, exibir=True):
  """
    Gera a representação geométrica 3D do espelhamento de v em relação
    ao plano gerado por u1 e u2 (análoga à Figura 1 do enunciado).
    """
  (v_3d, u1_3d, u2_3d, p_3d, vl_3d), eixos = _projetar_para_3d(
      v, u1, u2, proj, v_linha
  )

  fig = plt.figure(figsize=(9, 7.5))
  ax = fig.add_subplot(111, projection="3d")

  # Dimensionamento dinâmico do paralelogramo que representa o plano do espelho
  u1_unit = u1_3d / np.linalg.norm(u1_3d)
  u2_unit = u2_3d / np.linalg.norm(u2_3d)
  escala_plano = (
      max(
          np.linalg.norm(u1_3d),
          np.linalg.norm(u2_3d),
          np.linalg.norm(p_3d),
          np.linalg.norm(v_3d) * 0.85,
      )
      * 1.25
  )

  c1 = escala_plano * u1_unit
  c2 = escala_plano * u2_unit
  vertices_plano = np.array([-c1 - c2, c1 - c2, c1 + c2, -c1 + c2])

  plano = Poly3DCollection(
      [vertices_plano],
      alpha=0.22,
      facecolor="#7f8c8d",
      edgecolor="#34495e",
      linewidth=1.0,
      linestyle="--",
  )
  ax.add_collection3d(plano)

  # Origem e projeção ortogonal sobre o plano
  ax.scatter(0, 0, 0, color="black", s=45, zorder=5)
  ax.text(0, 0, 0, "  origem", fontsize=9, fontweight="bold", color="black")
  ax.scatter(*p_3d, color="#2c3e50", s=30, zorder=5)

  # Trajetória ortogonal da reflexão (v -> p -> v') e projeção no plano (0 -> p)
  trajetoria = np.vstack([v_3d, p_3d, vl_3d])
  ax.plot(
      trajetoria[:, 0],
      trajetoria[:, 1],
      trajetoria[:, 2],
      color="#2c3e50",
      linestyle=":",
      linewidth=1.5,
      label="Direção normal (v → p → v')",
  )
  ax.plot(
      [0, p_3d[0]],
      [0, p_3d[1]],
      [0, p_3d[2]],
      color="#7f8c8d",
      linestyle="--",
      linewidth=1.2,
      label="Projeção p no plano",
  )

  # Vetores principais
  vetores_plot = [
      (v_3d, "#1f77b4", 2.6, "v (vetor original)", "v"),
      (vl_3d, "#d62728", 2.6, "v' (imagem espelhada)", "v'"),
      (u1_3d, "#2ca02c", 1.9, "u1 (gerador do plano)", "u1"),
      (u2_3d, "#17becf", 1.9, "u2 (gerador do plano)", "u2"),
  ]

  for vec, cor, largura, legenda, rotulo in vetores_plot:
    ax.quiver(
        0,
        0,
        0,
        vec[0],
        vec[1],
        vec[2],
        color=cor,
        linewidth=largura,
        arrow_length_ratio=0.10,
        label=legenda,
    )
    ax.text(
        vec[0] * 1.06,
        vec[1] * 1.06,
        vec[2] * 1.06,
        rotulo,
        color=cor,
        fontsize=10,
        fontweight="bold",
    )

  # Proporção 1:1:1 nos três eixos para preservar ortogonalidade visual (90°)
  todos_pontos = np.vstack(
      [np.zeros((1, 3)), v_3d, vl_3d, u1_3d, u2_3d, p_3d, vertices_plano]
  )
  limite = np.max(np.abs(todos_pontos)) * 1.15
  ax.set_xlim([-limite, limite])
  ax.set_ylim([-limite, limite])
  ax.set_zlim([-limite, limite])
  ax.set_box_aspect([1, 1, 1])

  ax.set_xlabel(eixos[0])
  ax.set_ylabel(eixos[1])
  ax.set_zlabel(eixos[2])
  ax.set_title(
      f"Reflexão Ortogonal em ℝ^{v.shape[0]} — Espelho span{{u1, u2}}", pad=14
  )
  ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.98), fontsize=8.5)
  ax.grid(True, linestyle=":", alpha=0.5)

  plt.tight_layout()
  if salvar_em:
    plt.savefig(salvar_em, dpi=300, bbox_inches="tight")
  if exibir:
    plt.show()
  else:
    plt.close(fig)


def imagem_espelhada(v, u1, u2, plotar=False, salvar_em=None):
  """
    Retorna a imagem espelhada de um vetor coluna n-dimensional v em relação
    ao plano gerado pelos vetores coluna u1 e u2, verificando internamente
    as invariantes geométricas da reflexão ortogonal e opcionalmente gerando
    a visualização gráfica do resultado.

    Parâmetros:
        v         : array-like de formato (n, 1) - vetor a ser espelhado.
        u1        : array-like de formato (n, 1) - primeiro vetor gerador do plano.
        u2        : array-like de formato (n, 1) - segundo vetor gerador do plano.
        plotar    : bool - exibe a figura 3D interativa (padrão: False).
        salvar_em : str | None - caminho de arquivo (ex.: 'espelhamento.png')
                    para salvar a imagem gerada (padrão: None).

    Retorno:
        v_linha : numpy.ndarray de formato (n, 1) - imagem espelhada de v.
    """
  v = np.asarray(v, dtype=float)
  u1 = np.asarray(u1, dtype=float)
  u2 = np.asarray(u2, dtype=float)

  # 1. Validação das dimensões como vetores coluna (n, 1)
  if v.ndim != 2 or v.shape[1] != 1:
    raise ValueError(
        f"O primeiro argumento deve ser um vetor coluna (n, 1). Recebido:"
        f" {v.shape}."
    )
  if u1.shape != v.shape or u2.shape != v.shape:
    raise ValueError(
        "Os três argumentos devem ser vetores coluna de mesma dimensão (n, 1)."
    )
  if v.shape[0] < 2:
    raise ValueError(
        "A dimensão n deve ser maior ou igual a 2 para existir um plano."
    )

  # 2. Base ortonormal Q (n x 2) do plano via fatoração QR reduzida
  A = np.hstack((u1, u2))
  Q, R = np.linalg.qr(A, mode="reduced")

  tol_posto = np.finfo(float).eps * max(A.shape) * np.linalg.norm(A, ord=2)
  if np.linalg.matrix_rank(R, tol=tol_posto) < 2:
    raise ValueError(
        "Os vetores u1 e u2 são linearmente dependentes e não definem um"
        " plano."
    )

  # 3. Projeção ortogonal p = Q(Q^T v) e reflexão v' = 2p - v
  proj = Q @ (Q.T @ v)
  v_linha = 2.0 * proj - v

  # 4. Verificação interna das invariantes geométricas da reflexão
  norma_v = np.linalg.norm(v)
  norma_v_linha = np.linalg.norm(v_linha)
  escala = max(1.0, norma_v)

  if not np.isclose(norma_v_linha, norma_v, rtol=1e-9, atol=1e-12):
    raise RuntimeError(
        f"Falha na verificação: norma não preservada ({norma_v_linha} !="
        f" {norma_v})."
    )

  deslocamento = v_linha - v
  prod_u1 = (deslocamento.T @ u1).item()
  prod_u2 = (deslocamento.T @ u2).item()

  if not np.isclose(
      prod_u1, 0.0, atol=1e-12 * escala * max(1.0, np.linalg.norm(u1))
  ):
    raise RuntimeError(
        f"Falha na verificação: (v' - v) não é ortogonal a u1 ({prod_u1})."
    )
  if not np.isclose(
      prod_u2, 0.0, atol=1e-12 * escala * max(1.0, np.linalg.norm(u2))
  ):
    raise RuntimeError(
        f"Falha na verificação: (v' - v) não é ortogonal a u2 ({prod_u2})."
    )

  ponto_medio = 0.5 * (v + v_linha)
  if not np.allclose(
      Q @ (Q.T @ ponto_medio), ponto_medio, rtol=1e-9, atol=1e-12 * escala
  ):
    raise RuntimeError(
        "Falha na verificação: o ponto médio (v + v')/2 não pertence ao plano."
    )

  # 5. Geração da imagem dos vetores
  if plotar or salvar_em is not None:
    plotar_espelhamento(
        v, u1, u2, proj, v_linha, salvar_em=salvar_em, exibir=plotar
    )

  return v_linha


if __name__ == "__main__":
  # Exemplo 1: Espelhamento em R^3 com plano inclinado (exibe e salva PNG)
  v = np.array([[1.0], [0.0], [0.0]])
  u1 = np.array([[1.0], [1.0], [0.0]])
  u2 = np.array([[0.0], [1.0], [1.0]])

  v_esp = imagem_espelhada(v, u1, u2, plotar=True, salvar_em="espelho_R3.png")
  print("v espelhado (R^3):\n", v_esp)

  # Exemplo 2: Espelhamento em R^4 (projeção isométrica automática para 3D)
  v4 = np.array([[2.0], [-1.0], [3.0], [4.0]])
  e1 = np.array([[1.0], [0.0], [0.0], [0.0]])
  e2 = np.array([[0.0], [1.0], [0.0], [0.0]])

  v4_esp = imagem_espelhada(
      v4, e1, e2, plotar=True, salvar_em="espelho_R4.png"
  )
  print("\nv espelhado (R^4):\n", v4_esp)