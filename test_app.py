"""Run: python test_app.py"""
import json

import app
from app import APPROVE, Reply, apply_edit, block, parse_block

app.categories = lambda: ["Birthday", "Anniversary", "Marriage"]  # no network in tests

p = {"data": json.dumps({"product_name": "Brass Diya", "description": "Hand made brass diya.",
                         "price": 450, "purchase_price": 300, "quantity": 4,
                         "categories": ["Birthday"], "n_images": 5, "images": [1, 2, 3, 4, 5]})}

# bot's block round-trips unchanged
d = json.loads(p["data"])
assert apply_edit(p, parse_block(block(7, d, "2026-12-08"))) == d

# intern's edit, in the first sample's style (= and trailing commas)
f = parse_block("product_id=7,\nproduct_name: Brass Diya Large,\nimages: image-1, image-3, image-4\nprice: Rs. 1,500,")
d = apply_edit(p, f)
assert f["product_id"] == "7" and d["product_name"] == "Brass Diya Large"
assert d["images"] == [1, 3, 4] and d["price"] == 1500
assert d["description"] == "Hand made brass diya."  # untouched field kept

# categories: case-insensitive, canonical names, deduped; purchase_price 0 allowed
d = apply_edit(p, parse_block("product_id: 7\ncategories: marriage, BIRTHDAY, Marriage\npurchase_price: 0\nquantity: 12"))
assert d["categories"] == ["Marriage", "Birthday"] and d["purchase_price"] == 0 and d["quantity"] == 12
f = parse_block("purchase_price: 300\nproduct_id: 7")
assert f["purchase_price"] == "300" and "price" not in f  # not read as price

# verifier: block + "thik xa" in any position, WhatsApp copy prefix
text = "[08/12/26, 3:15 pm] Bot: product_id: 7\nprice: 900\nthik xa"
f = parse_block(APPROVE.sub("", text))
assert f["product_id"] == "7" and apply_edit(p, f)["price"] == 900

# description wrapped onto two lines is joined
assert parse_block("product_id: 7\ndescription: line one\nline two")["description"] == "line one line two"

# rejected edits
for bad in ["images: image-9", "images: none", "price: free", f"description: {'x' * 201}", "product_name:", "categories: Diwali", "quantity: 1.5", "price: 0"]:
    try:
        apply_edit(p, parse_block("product_id: 7\n" + bad))
        raise AssertionError(bad)
    except Reply:
        pass

assert parse_block("ok") is None
print("ok")

# Groq answer -> product: <think> block with braces, fences, strings for numbers, unknown categories dropped
from app import normalize, parse_json
raw = parse_json('<think>maybe {price: 5}?</think>\n```json\n{"product_name": " Brass Diya ", "description": "' + "y" * 300 +
                 '", "categories": ["birthday", "Diwali", "Birthday"], "price": "Rs. 1,500", "purchase_price": null,'
                 ' "quantity": "2 pcs", "meta_word": "diya", "meta_description": "brass diya"}\n```')
d = normalize(raw)
assert d["product_name"] == "Brass Diya" and len(d["description"]) <= 200 and d["categories"] == ["Birthday"]
assert d["price"] == 1500 and d["purchase_price"] == 0 and d["quantity"] == 2
assert normalize({})["quantity"] == 1 and normalize({})["product_name"] == "?"
try:
    parse_json("<think>no idea</think> sorry")
    raise AssertionError("no JSON should fail")
except RuntimeError:
    pass
print("groq parsing ok")
