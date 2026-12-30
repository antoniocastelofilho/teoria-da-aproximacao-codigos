# Teoria da Aproximação: códigos do livro

Códigos em Python do livro *Teoria da Aproximação*, de Antonio Castelo Filho. São 38 códigos dos métodos, iguais às listagens impressas, e os 11 programas que geram as figuras e os números das tabelas.

English version: the codes of the English edition, *Approximation Theory*, are in the folder [english](english/README.md).

## Como começar

É preciso ter Python 3 com NumPy, SciPy e Matplotlib. No Terminal, dentro desta pasta:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python exemplos/capitulo_01.py
```

No Windows, a segunda linha é `.venv\Scripts\activate`, e `python3` pode chamar-se `python` ou `py`.

Cada programa em `exemplos/` usa os códigos de um capítulo e mostra os resultados na tela. A maioria leva poucos segundos.

## O que há em cada pasta

| Pasta | Conteúdo |
|---|---|
| `Codigos/python/` | os códigos dos métodos, cada um em um arquivo com o nome da função |
| `exemplos/` | um programa curto por capítulo, para ver os códigos funcionando |
| `Codigos/figuras/` | os programas que geram as figuras e os números das tabelas |
| `Figuras/` | as figuras do livro, em PDF |
| `english/` | os mesmos códigos, exemplos e figuras, da edição em inglês |

## Onde está cada código

O número e a página são os do livro.

### Capítulo 1: Weierstrass e os Polinômios de Bernstein

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 1.1 | 17 | [`bernstein`](Codigos/python/bernstein.py) | Avaliação de *Bₙf* pela recorrência da base |  |
| 1.2 | 17 | [`erro_bernstein`](Codigos/python/erro_bernstein.py) | Erro máximo de *Bₙf* em uma malha uniforme | [`bernstein`](Codigos/python/bernstein.py) |

### Capítulo 2: Melhor Aproximação e Chebyshev

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 2.1 | 41 | [`resolve_referencia`](Codigos/python/resolve_referencia.py) | Solução de (2.3) em uma referência |  |
| 2.2 | 41 | [`troca_referencia`](Codigos/python/troca_referencia.py) | Troca de pontos da referência |  |
| 2.3 | 42 | [`remez`](Codigos/python/remez.py) | Algoritmo de Remez | [`resolve_referencia`](Codigos/python/resolve_referencia.py), [`troca_referencia`](Codigos/python/troca_referencia.py) |
| 2.4 | 43 | [`pade`](Codigos/python/pade.py) | Aproximante de Padé |  |
| 2.5 | 44 | [`remez_racional`](Codigos/python/remez_racional.py) | Algoritmo de Remez para funções racionais | [`troca_referencia`](Codigos/python/troca_referencia.py) |

### Capítulo 3: Ordem de Aproximação

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 3.1 | 62 | [`aproxima_fk`](Codigos/python/aproxima_fk.py) | Aproximação pelo núcleo de Fejér-Korovkin |  |

### Capítulo 4: Interpolação

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 4.1 | 77 | [`diferencas_divididas`](Codigos/python/diferencas_divididas.py) | Diferenças divididas |  |
| 4.2 | 77 | [`baricentrica`](Codigos/python/baricentrica.py) | Avaliação do interpolador pela fórmula baricêntrica |  |
| 4.3 | 77 | [`constante_lebesgue`](Codigos/python/constante_lebesgue.py) | Constante de Lebesgue, calculada em uma malha | [`baricentrica`](Codigos/python/baricentrica.py) |

### Capítulo 5: Mínimos Quadrados

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 5.1 | 103 | [`mq_restrito`](Codigos/python/mq_restrito.py) | Mínimos quadrados com restrições de igualdade |  |
| 5.2 | 103 | [`mq_moveis`](Codigos/python/mq_moveis.py) | Mínimos quadrados móveis em uma variável |  |
| 5.3 | 104 | [`mq_positivos`](Codigos/python/mq_positivos.py) | Mínimos quadrados com coeficientes não negativos |  |
| 5.4 | 104 | [`fft`](Codigos/python/fft.py) | Transformada rápida de Fourier |  |
| 5.5 | 105 | [`coef_chebyshev`](Codigos/python/coef_chebyshev.py) | Coeficientes de Chebyshev do interpolador |  |
| 5.6 | 105 | [`clenshaw`](Codigos/python/clenshaw.py) | Avaliação de uma soma de Chebyshev |  |
| 5.7 | 106 | [`validacao`](Codigos/python/validacao.py) | Medida da validação cruzada |  |

### Capítulo 6: Curvas de Bézier

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 6.1 | 122 | [`casteljau`](Codigos/python/casteljau.py) | Algoritmo de de Casteljau com subdivisão |  |
| 6.2 | 122 | [`desenha_bezier`](Codigos/python/desenha_bezier.py) | Desenho por subdivisão, com tolerância garantida | [`casteljau`](Codigos/python/casteljau.py) |
| 6.3 | 122 | [`eleva_grau`](Codigos/python/eleva_grau.py) | Elevação de grau |  |

### Capítulo 7: Splines e B-splines

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 7.1 | 141 | [`spline_cubica`](Codigos/python/spline_cubica.py) | Spline cúbica interpolante, completa ou natural |  |
| 7.2 | 142 | [`base_bspline`](Codigos/python/base_bspline.py) | Matriz dos valores das B-splines |  |
| 7.3 | 142 | [`de_boor`](Codigos/python/de_boor.py) | Algoritmo de de Boor |  |
| 7.4 | 144 | [`spline_suave`](Codigos/python/spline_suave.py) | Spline cúbica de suavização |  |

### Capítulo 8: NURBS

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 8.1 | 159 | [`nurbs`](Codigos/python/nurbs.py) | Pontos de uma curva NURBS | [`de_boor`](Codigos/python/de_boor.py) |
| 8.2 | 160 | [`circulo_nurbs`](Codigos/python/circulo_nurbs.py) | Círculo unitário como NURBS de grau 2 |  |
| 8.3 | 160 | [`insere_no`](Codigos/python/insere_no.py) | Inserção de um nó |  |

### Capítulo 9: Aproximação em Várias Variáveis

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 9.1 | 175 | [`linear_triangulos`](Codigos/python/linear_triangulos.py) | Interpolação linear em uma triangulação |  |
| 9.2 | 176 | [`mq_moveis_2d`](Codigos/python/mq_moveis_2d.py) | Mínimos quadrados móveis no plano |  |

### Capítulo 10: Funções de Base Radial

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 10.1 | 191 | [`rbf`](Codigos/python/rbf.py) | Interpolação e suavização por funções radiais |  |
| 10.2 | 191 | [`placa_fina`](Codigos/python/placa_fina.py) | Spline de placa fina |  |

### Capítulo 11: Aplicações

| Código | Página | Arquivo | O que faz | Usa |
|---|---|---|---|---|
| 11.1 | 215 | [`galerkin`](Codigos/python/galerkin.py) | Método de Galerkin para o problema (11.3) |  |
| 11.2 | 216 | [`coons`](Codigos/python/coons.py) | Fórmula de Coons e teste do Teorema 11.12 |  |
| 11.3 | 216 | [`poisson_mef`](Codigos/python/poisson_mef.py) | Elementos finitos lineares para a equação de Poisson |  |
| 11.4 | 217 | [`poisson_rbf`](Codigos/python/poisson_rbf.py) | Colocação simétrica com gaussianas |  |
| 11.5 | 218 | [`rede`](Codigos/python/rede.py) | Rede neural com uma camada, treinada pelo método Adam |  |
| 11.6 | 221 | [`equidistribui`](Codigos/python/equidistribui.py) | Malha que equidistribui a integral de g |  |

As listagens do livro omitem as primeiras linhas do arquivo, com os `import`. Os arquivos daqui estão completos. A coluna "Usa" indica os outros códigos de que cada um precisa: guarde-os na mesma pasta.

## Usar um código no seu programa

Os arquivos de `Codigos/python/` só definem funções, e por isso não mostram nada quando executados sozinhos. Para usar um deles, abra o Python nessa pasta:

```python
import numpy as np
from bernstein import bernstein

x = np.linspace(0, 1, 5)
print(bernstein(np.exp, 20, x))
```

Para usá-los a partir de outra pasta, acrescente antes o caminho, como fazem os programas de `exemplos/`:

```python
import sys
sys.path.insert(0, "caminho/para/Codigos/python")
```

## Refazer as figuras e as tabelas

```
python Codigos/figuras/figuras_cap1.py
```

| Programa | Figuras do livro |
|---|---|
| [`figuras_cap1.py`](Codigos/figuras/figuras_cap1.py) | 1.1, 1.2, 1.3 |
| [`figuras_cap2.py`](Codigos/figuras/figuras_cap2.py) | 2.1, 2.2, 2.3 |
| [`figuras_cap3.py`](Codigos/figuras/figuras_cap3.py) | 3.1, 3.2 |
| [`figuras_cap4.py`](Codigos/figuras/figuras_cap4.py) | 4.1, 4.2 |
| [`figuras_cap5.py`](Codigos/figuras/figuras_cap5.py) | 5.1, 5.2, 5.3 |
| [`figuras_cap6.py`](Codigos/figuras/figuras_cap6.py) | 6.1, 6.2, 6.3 |
| [`figuras_cap7.py`](Codigos/figuras/figuras_cap7.py) | 7.1, 7.2, 7.3 |
| [`figuras_cap8.py`](Codigos/figuras/figuras_cap8.py) | 8.1, 8.2, 8.3 |
| [`figuras_cap9.py`](Codigos/figuras/figuras_cap9.py) | 9.1, 9.2 |
| [`figuras_cap10.py`](Codigos/figuras/figuras_cap10.py) | 10.1, 10.2 |
| [`figuras_cap11.py`](Codigos/figuras/figuras_cap11.py) | 11.1, 11.2, 11.3 |

Os programas gravam as figuras em `Figuras/`, por cima das que estão lá. Os números das tabelas aparecem na tela ou, nos Capítulos 1 a 4, vão para arquivos `tabela_*.tex` em `Codigos/figuras/`. Os programas dos Capítulos 9, 10 e 11 podem levar alguns minutos.

## Diferenças em relação ao livro

Dois valores são dominados pelo erro de arredondamento e mudam com o computador e a versão da NumPy: o erro da gaussiana para N = 1600, na Tabela 10.2, e o das gaussianas para n = 20, na Tabela 11.4. Espere a ordem de grandeza, ou menos, e não os mesmos algarismos.

Testado com Python 3.13.18, NumPy 2.6.0, SciPy 1.18.1 e Matplotlib 3.11.2.

## Licença

Os códigos têm a licença MIT, no arquivo [LICENSE](LICENSE): podem ser usados, modificados e distribuídos, desde que se mantenha o aviso de autoria. A licença não se estende ao texto do livro nem às figuras em `Figuras/`.
