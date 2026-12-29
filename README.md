# Мультимедіа-системи. Практичні та лабораторні роботи

ХНУРЕ, група ПЗПІ-23-9, Михайленко Денис.

| Робота | Зміст | Матеріали | Звіт |
|---|---|---|---|
| ПЗ1 | Графічний редактор, колірні схеми, стиснення зображень | [pz1](pz1) | [PZ1.pdf](reports/PZ1.pdf) |
| ПЗ2 | Стиснення звуку, програвач, розпізнавання мовлення, бот | [pz2](pz2) | [PZ2.pdf](reports/PZ2.pdf) |
| ПЗ3 | Відстеження людей за відео з камер міста | – | [PZ3.pdf](reports/PZ3.pdf) |
| ЛБ1 | Запис і монтаж звуку в Audacity | [lb1](lb1) | [LB1.pdf](reports/LB1.pdf) |
| ЛБ2 | Розпізнавання об'єктів, ImageAI | [lb2](lb2) | [LB2.pdf](reports/LB2.pdf) |
| ЛБ3 | Виявлення та розпізнавання облич, OpenCV | [lb3](lb3) | [LB3.pdf](reports/LB3.pdf) |
| ЛБ4 | Відеомонтаж у Vegas Pro | [lb4](lb4) | [LB4.pdf](reports/LB4.pdf) |

## Запуск

```
pip install -r requirements.txt
cd pz1
python editor.py
```

Решта програм запускається так само зі своїх тек. Боту потрібен токен у змінній `BOT_TOKEN`, без нього працює `python bot.py --console`.

Для ЛБ2 потрібні Python 3.7, TensorFlow 1.15.3, Keras 2.3.1 та ImageAI 2.1.5, а моделі `resnet50_weights_tf_dim_ordering_tf_kernels.h5` і `yolo.h5` слід покласти в `tools/models`. Відео для `detect_video.py` передається параметром.

## Джерела

- відео з людьми в ЛБ3 і ЛБ4: Intel IoT Devkit, CC BY 4.0;
- звук кроків: BigSoundBank, № 0165;
- тестові фото в ЛБ2: ImageAI;
- відео з пішоходами і каскади Хаара в ЛБ3: OpenCV.
