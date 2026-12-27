"""
The page Formula Sheets: shows a sheet, lists its formulas, and searches in all the sheets.
The formulas are in sheet_data.py, their drawing is in sheet_cards.py and sheet_figures.py.
"""
import re

from .sheet_cards import draw_sheet
from .sheet_data import SHEETS


def show_sheet(sheet, card=None, law=None):
    """
    sheet: a name from SHEETS;  card, law: the numbers of the chosen card and formula, or None
    Returns (lines, plot function)
    """
    cards = SHEETS[sheet]
    lines = [sheet, ""]
    if card is None:
        for q in cards:
            lines += [*q.text(), ""]
        return lines[:-1], lambda fig: draw_sheet(fig, sheet, cards)
    q = cards[card]
    text = q.text()
    if law is not None and len(q.laws) > 1:         # an arrow at the chosen formula
        text[law + 1] = "→ " + text[law + 1][2:]
    return lines + text, lambda fig: draw_sheet(fig, sheet, [q], law)


def sheet_items(sheet):
    """What the list on the page shows for a sheet: [(text, card, law)]"""
    items = [("The whole sheet", None, None)]
    for k, card in enumerate(SHEETS[sheet]):
        if len(card.laws) == 1:
            items.append((f"{card.title}:  {card.lines(0)}", k, 0))
            continue
        items.append((card.title, k, None))
        items += [("      " + card.lines(n), k, n) for n in range(len(card.laws))]
    return items


# Some words for the search in Arabic, without the article
ARABIC = dict(line.split(" ", 1) for line in """\
مساحه area
حجم volume
محيط perimeter circumference
سطح surface
دائره circle
كره sphere
مثلث triangle
قائم right
فيثاغورس pythagorean
مربع square
مستطيل rectangle
مكعب cube
مخروط cone
اسطوانه cylinder
متوازي parallelogram
منحرف trapezoid
زاويه angle
مسافه distance
ميل slope
منتصف midpoint
مستقيم line
مشتقه derivative
تفاضل derivative
تكامل integral
نهايه limit
مجموع sum
جيب sin
قاطع sec
ظل tan
مصفوفه matrix
محدد determinant
متوسط mean average
وسيط median
منوال mode
تباين variance
احتمال probability
قسمه divisible
صاروخ rocket
مكبر amplifier
شبكه network
كتله mass
شغل work
شحنه charge
تيار current
""".strip().split("\n"))


def search_text(text):
    """The same letters for everything that can be typed in more than one way."""
    text = text.casefold().replace("cosec", "csc")
    for old, new in {"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "جيب التمام": "cos",
                     "جيب تمام": "cos", "ظل التمام": "cot", "ظل تمام": "cot",
                     "متوازي المستطيلات": "solid", "متوازي مستطيلات": "solid", "²": "^2", "³": "^3",
                     "π": "pi", "√": "sqrt", "·": "*"}.items():
        text = text.replace(old, new)
    return text


def find_laws(text):
    """
    All the formulas with every word of the text: [(text, sheet, card, law)]
    First those with the text as it was typed, last the cards without such a formula.
    """
    wanted = []
    for word in search_text(text).split():
        words = ARABIC.get(word) or ARABIC.get(re.sub("^و?ال(?=..)", "", word)) or word
        if words == word and "ء" <= word[0] <= "ي":
            continue                                # an unknown Arabic word, such as  قانون
        # from the start of a word, so that  tan  does not find  distance
        wanted.append(re.compile("|".join(("(?<![a-z])" if q[0].isalpha() else "") + re.escape(q)
                                          for q in words.split())))

    def fits(text):
        text = search_text(text)
        return all(q.search(text) for q in wanted)
    found = []
    for sheet, cards in SHEETS.items() if wanted else ():
        for k, card in enumerate(cards):
            hits = [n for n in range(len(card.laws))
                    if fits(f"{sheet} {card.title} {card.lines(n)}")]
            if hits:
                found += [(f"{card.title}:  {card.lines(n)}", sheet, k, n) for n in hits]
            elif fits(" ".join([sheet, *card.text()])):
                found.append((card.title, sheet, k, None))
    return sorted(found, key=lambda q: (q[3] is None, search_text(text) not in search_text(q[0])))
