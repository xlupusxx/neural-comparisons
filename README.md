# Redes con objetivos distintos: ¿aprenden lo mismo por dentro?

Quise saber si redes neuronales que ven **las mismas imágenes** (CIFAR-10), pero que persiguen
**objetivos distintos**, terminan aprendiendo lo mismo por dentro. Para eso entrené varias redes, una
por objetivo, y repetí todo en **tres arquitecturas**. Después medí, capa por capa, qué tanto se
parecen sus representaciones internas con CKA, dentro de cada arquitectura y entre arquitecturas, y
al final las comparé con neuronas reales de ratón y de mono.

> **Sobre cómo lo hice.** Este proyecto lo hice en colaboración con Claude (Anthropic), un asistente
> de IA. Yo planteé la pregunta y las decisiones del experimento (qué objetivos, qué arquitecturas,
> comparar con el cerebro, la escala grande) y corrí los entrenamientos en mi Mac. Claude escribió
> buena parte del código y de los textos conmigo, y lo he ido revisando y estudiando pieza por pieza
> para entenderlo a fondo.

| Objetivo | Qué aprende a hacer | ¿Usa etiquetas? |
|---|---|---|
| Clasificación | decir qué objeto es (10 clases) | sí |
| Autoencoder | reconstruir la imagen pasando por un cuello de botella | no |
| Quitar ruido | reconstruir la imagen limpia a partir de una con ruido | no |
| Colorización | ver la imagen en grises y devolverle el color | no |
| Rotación | adivinar si la imagen se giró 0, 90, 180 o 270° | no |
| Contrastivo (SimCLR) | reconocer que dos recortes distorsionados vienen de la misma foto | no |

Líneas base: entrené cada objetivo con **dos semillas** (mismo objetivo, distinta
inicialización: es el techo de parecido razonable) y agregué dos **redes sin entrenar**.

| Arquitectura | Qué es | Parámetros |
|---|---|---|
| CNN | 4 bloques de 2 convoluciones: 32×32 → 16×16 → 8×8 → 4×4 | 1.2 M |
| ResNet | mismos anchos y resoluciones, el doble de capas y con atajos residuales | 2.8 M |
| ViT | Vision Transformer: parches de 4×4 (64 fichas), 8 bloques de atención, dimensión 192 | 3.6 M |

De cada red medí 5 capas a cuartos de su profundidad (`bloque1` a `bloque4`) más `global`, el
vector final. En el ViT, los bloques 1 a 4 son las salidas de sus bloques de atención 2, 4, 6 y 8.
Dentro de una arquitectura, lo que cambia entre objetivos es solo la cabeza que va encima.

## Cómo correrlo

```bash
git clone https://github.com/xlupusxx/redes-objetivos.git
cd redes-objetivos
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python entrenar.py --max-minutos 20   # repítelo hasta que diga que no falta nada
python comparar.py                    # CKA + sondas lineales -> resultados/
python graficas.py                    # figuras -> figs/
```

* **Entrenamientos cortos y con checkpoint.** Cada red se guarda al final de cada época en
  `checkpoints/`. Si el proceso se corta, vuelve a correr `entrenar.py` y sigue donde se quedó.
  `--max-minutos` lo detiene limpio al terminar una época. `--red vit-rotacion_s0` entrena solo una.
* Usa la GPU si hay: `mps` en Mac con Apple Silicon, `cuda` en Colab, y si no, CPU.
* Por omisión, 8 épocas por red (`EPOCAS` en `config.py`); son 14 redes por arquitectura (12 entrenadas
  y 2 sin entrenar), 42 en total. `--arq vit` entrena solo una arquitectura.
* En **Colab gratis**: sube la carpeta (o clona el repo), `pip install scipy` y corre los mismos
  tres comandos con el entorno en GPU. Guarda `checkpoints/` en Drive si quieres retomar.
* `--sinteticos` en los tres scripts usa imágenes al azar: sirve solo para probar que el código corre.

## Escala grande (64×64, para comparar con el cerebro del mono)

```bash
ESCALA=grande python entrenar.py --max-minutos 25   # repetir hasta que no falte nada
ESCALA=grande python comparar.py
ESCALA=grande python graficas.py
```

Usa Tiny ImageNet (100 000 imágenes de 64×64, 200 clases; se descarga sola, 237 MB) y redes con el
doble de canales (CNN 4.7 M, ResNet 11 M y ViT 14 M parámetros; el ViT usa parches de 8×8). Son 4 épocas
por red. Todo se guarda aparte: `checkpoints_grande/`, `modelos_grande/`, `resultados_grande/` y
`figs_grande/`.

## En una GPU de la nube (Azure)

`nube/azure.sh` deja todo listo y corriendo en una máquina Ubuntu con GPU NVIDIA: instala el
controlador si falta, Python y las dependencias, clona el repo, entrena la escala grande, compara las
redes entre sí y con el cerebro, y deja todo en `~/resultados_grande.tar.gz`. Ver los pasos en
[`nube/AZURE.md`](nube/AZURE.md).

## Comparación con el cerebro

```bash
python cerebro_datos.py      # una vez: ratón (Allen, ~11 GB de descarga) y mono (DiCarlo, ~300 MB)
python comparar_cerebro.py   # RSA y CKA de cada capa contra cada área, divididos entre el techo de ruido
python graficas_cerebro.py
```

## Qué se mide

* **CKA lineal sin sesgo** (Kornblith et al. 2019; estimador de Song et al. 2012) entre todos los
  pares (red, capa), con las mismas 2 000 imágenes de prueba. 1 = la misma representación salvo
  rotaciones y escala; 0 = nada en común. Cada red ve las imágenes en su formato natural: la de
  colorización en grises, las demás en color, sin ruido ni rotación.
* **Sonda lineal**: una regresión logística sobre cada capa (promediada espacialmente) para ver
  cuánta información de la clase hay ahí, aunque la red nunca haya visto etiquetas.

Mis figuras y conclusiones están en [`REPORTE.md`](REPORTE.md).
