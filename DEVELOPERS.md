<div dir="rtl">

# دليل المبرمج: برنامج حل المعادلات (Equation Solver)

## التشغيل

</div>

```bash
pip install -r requirements.txt
```

```bash
python equation_solver.py
```

<div dir="rtl">

## أين أجد كل شيء؟

الملفات كلها في المجلد `eqsolver`، وأول سطر في كل ملف يشرح عمله.

**ملفات الحل** (كل موضوع في ملف):

| الملف | عمله |
|---|---|
| `equations.py` | معادلة واحدة، وعدة مجاهيل، وأنظمة المعادلات |
| `differential.py` | المعادلات التفاضلية |
| `geometry.py` | الأشكال الهندسية |
| `trigonometry.py` | المثلثات والمتطابقات |
| `calculus.py` | النهايات والمشتقات والتكاملات والمتسلسلات |
| `physics.py` | تكاملات الفيزياء البسيطة |
| `integrals.py` | التكاملات الثلاثون: زمن ومسار وسطح وحجم |
| `matrix_types.py` | أنواع المصفوفات |
| `matrix_operations.py` | العمليات على المصفوفات |
| `stats.py` | الإحصاء والاحتمالات |
| `numerical.py` | التحليل العددي |
| `vectors.py` | المتجهات |
| `fifty_formulas.py` | صفحة الخمسين قانونًا: جدول القوانين ومحرك واحد يحلها كلها |
| `any_problem.py` | الصندوق الواحد لأي مسألة |

**ملفات بيانات فقط** (بلا خطوات حل): `calculus_formulas.py` و `physics_topics.py` و `integrals_topics.py`

**ملفات مشتركة** (تستعملها كل ملفات الحل):

| الملف | عمله | المكتبة |
|---|---|---|
| `reading.py` | قراءة ما يكتبه المستخدم | sympy |
| `formatting.py` | تحويل الأرقام والصيغ إلى نص | sympy |
| `numeric.py` | الحساب العددي السريع | numpy |
| `background.py` | الحساب الرمزي البطيء في عملية منفصلة | sympy, multiprocessing |
| `plotting.py` | الألوان والمحاور والأسهم | matplotlib |
| `matrix_tools.py` | قراءة المصفوفات وكتابتها ورسمها | numpy |
| `topics.py` | يجمع مواضيع الإحصاء والعددي والمتجهات | |
| `pdf.py` | الحفظ بصيغة PDF | matplotlib |
| `errors.py` | يحدد مكان الخطأ | |

**النافذة** في المجلد `gui`، وهو الوحيد الذي يستعمل tkinter:

| الملف | عمله |
|---|---|
| `window.py` | النافذة وزر الحل |
| `pages.py` | صفحات البرنامج، كل صفحة صنف (class) واحد |
| `plot_area.py` | الرسم وتحريك الأسهم بالفأرة |
| `menus.py` | القوائم والحفظ |
| `settings.py` | الإعدادات والألوان |

## كيف أكتشف الخطأ؟

**1. من البرنامج نفسه:** إذا حدث خطأ يظهر مكانه في مربع الحل، مثل:

</div>

```
ZeroDivisionError: division by zero
Place:  calculus.py, line 64, in best_value
```

<div dir="rtl">

والتقرير الكامل يُحفظ في الملف `equation_solver_errors.txt` داخل مجلد المستخدم.

**2. بأمر واحد بعد كل تعديل:** يحل كل المواضيع ويرسمها ويقارنها بالنتائج الصحيحة المحفوظة.

</div>

```bash
python check.py
```

<div dir="rtl">

ولفحص ملف واحد فقط:

</div>

```bash
python check.py calculus
```

<div dir="rtl">

- العلامة `✗` تعني أن الموضوع توقف، ومعها اسم الملف ورقم السطر.
- العلامة `≠` تعني أن النتيجة تغيرت عن السابق.
- إذا كان التغيير مقصودًا فاحفظ النتائج الجديدة بالأمر `python check.py --save`.

## كيف أضيف شيئًا جديدًا؟

| أريد إضافة | ماذا أفعل |
|---|---|
| موضوع في الإحصاء | دالة `st_...` في `stats.py` وسطر في الجدول `STATISTICS` |
| موضوع في التحليل العددي | دالة `nu_...` في `numerical.py` وسطر في `NUMERICAL` |
| موضوع في المتجهات | دالة `ve_...` في `vectors.py` وسطر في `VECTORS` |
| عملية على المصفوفات | دالة `op_...` في `matrix_operations.py` وسطر في `OPERATIONS` |
| مسألة فيزياء | سطور في `physics_topics.py` فقط |
| قانون في صفحة 50 Formulas | سطران في الجدول `FORMULAS` في `fifty_formulas.py` |
| صفحة كاملة | صنف في `gui/pages.py` واسمه في القائمة `PAGES` |

كل دالة حل ترجع شيئين: `lines` وهي سطور الحل، و `plot` وهي دالة الرسم (أو `None`).

للرسم اكتب اللون هكذا `INK.BLUE`، لأن المستخدم يستطيع تغيير الألوان.

</div>
