"""WhatsApp product collector.

intern sends clip (as document) -> queue -> 5 bg-removed angles + details -> intern: "ok" or pasted edit
-> verifier number gets it -> verifier pastes block + "thik xa" -> POST to website.
WEBSITE_API empty (local testing): "thik xa" only saves the product as approved;
`python app.py publish` posts all approved products once WEBSITE_API is set.

Setup:
  cp .env.example .env   # fill in
  docker compose up -d --build   -> listens on 127.0.0.1:8081
  server: nginx forwards https://bot.utsavupahar.com to 127.0.0.1:8081 (Meta callback: .../webhook)
  laptop (testing): ngrok http 8081   -> use the https link it prints + /webhook
  Meta app -> WhatsApp -> Configuration: callback URL = that link + /webhook, verify token = WA_VERIFY_TOKEN,
  subscribe to "messages".
"""
import base64, hashlib, hmac, json, logging, multiprocessing, os, re, shutil, sqlite3, subprocess, tempfile
import sys, textwrap, threading
import urllib.request
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

env = os.environ.get
log = logging.getLogger("bot")
DB = env("DB_PATH", "products.db")
IMG_DIR = Path(DB).resolve().parent / "images"  # finished photos; uploaded to WhatsApp / the website from here
DEFAULT_CATEGORIES = ["Anniversary", "Baby-Shower", "Birthday", "Coorporate", "Graduations", "Marriage",
                      "Valentine"]  # from utsav.sql, used while no website is connected
GRAPH = env("GRAPH_URL", "https://graph.facebook.com/v23.0")
N_IMAGES, OK_IMAGES, DESC_MAX = 5, 3, 200
KEY = re.compile(r"(product_id|product_name|description|categories|images|purchase_price|price|quantity"
                 r"|created[-_]date)\s*[:=]\s*(.*)", re.I)
APPROVE = re.compile(r"thik\s*xa", re.I)
HELP = ("Send each product video as a DOCUMENT.\n"
        "Details correct? Reply 'ok' (or 'ok <product_id>'), first 3 images are used.\n"
        "To edit: copy the details, paste, change what's wrong, send.")


class Reply(Exception):
    """Message shown to the sender as-is."""


# ---------- storage ----------
def q(sql, *args):
    c = sqlite3.connect(DB, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        with c:
            return c.execute(sql, args).fetchall()
    finally:
        c.close()


SCHEMA = """CREATE TABLE IF NOT EXISTS products(
  id INTEGER PRIMARY KEY,                     -- no AUTOINCREMENT: ignored retries would burn ids
  sender TEXT NOT NULL,
  media_id TEXT UNIQUE NOT NULL,              -- dedupes Meta's webhook retries
  status TEXT NOT NULL DEFAULT 'queued',      -- queued processing review verify approved posting posted failed
  data TEXT, review_msg TEXT, error TEXT,
  created TEXT NOT NULL DEFAULT (date('now')))"""


def image_path(pid, n):
    return IMG_DIR / str(pid) / f"image-{n}.jpg"


# ---------- WhatsApp ----------
def http(url, data=None, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, data, headers or {}), timeout=300) as r:
        return r.read()


def graph(path, payload=None):
    h = {"Authorization": f"Bearer {os.environ['WA_TOKEN']}", "Content-Type": "application/json"}
    return json.loads(http(f"{GRAPH}/{path}", payload and json.dumps(payload).encode(), h))


def send(to, msg):
    r = graph(f"{os.environ['WA_PHONE_ID']}/messages", {"messaging_product": "whatsapp", "to": to, **msg})
    return r["messages"][0]["id"]


def send_text(to, text):
    return send(to, {"type": "text", "text": {"body": text}})


def upload_media(path):
    """Upload a photo to WhatsApp's own media storage; returns an id usable in messages for 30 days."""
    import httpx
    r = httpx.post(f"{GRAPH}/{os.environ['WA_PHONE_ID']}/media", timeout=120,
                   headers={"Authorization": f"Bearer {os.environ['WA_TOKEN']}"},
                   data={"messaging_product": "whatsapp", "type": "image/jpeg"},
                   files={"file": (Path(path).name, Path(path).read_bytes(), "image/jpeg")})
    r.raise_for_status()
    return r.json()["id"]


def download(media_id, path):
    url = graph(media_id)["url"]
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['WA_TOKEN']}",
                                               "User-Agent": "curl/8.0"})  # Meta's CDN rejects UA-less requests
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)


# ---------- processing ----------
def sharpness(path):
    from PIL import Image, ImageFilter, ImageStat
    im = Image.open(path).convert("L")
    im.thumbnail((512, 512))
    return ImageStat.Stat(im.filter(ImageFilter.FIND_EDGES)).var[0]


def pick_frames(video, out):
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", "fps=2", "-q:v", "2", f"{out}/f_%04d.jpg"],
                   check=True)
    files = sorted(Path(out).glob("f_*.jpg"))
    # ponytail: sharpest frame per equal time slice; add perceptual-hash dedupe if angles repeat
    slices = [files[i * len(files) // N_IMAGES:(i + 1) * len(files) // N_IMAGES] for i in range(N_IMAGES)]
    return [max(s, key=sharpness) for s in slices if s]


@cache
def rembg_session():
    import onnxruntime as ort
    from rembg import new_session
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False  # measured on a 1080p frame: isnet peak 1.6 GB -> 0.9 GB, same speed
    opts.enable_mem_pattern = False
    return new_session(env("REMBG_MODEL", "isnet-general-use"), sess_opts=opts)


def cutout(src, dst, size=1200):
    from PIL import Image
    from rembg import remove
    fg = remove(Image.open(src), session=rembg_session())
    box = fg.getchannel("A").getbbox()
    if box:
        fg = fg.crop(box)
    side = int(max(fg.size) * 1.15)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(fg, ((side - fg.width) // 2, (side - fg.height) // 2), fg)
    canvas.resize((size, size), Image.LANCZOS).save(dst, "JPEG", quality=90)  # WhatsApp images: jpeg/png only


def groq(path, **kw):
    """Groq's OpenAI-compatible API: Whisper for speech, a vision LLM for the details."""
    import httpx
    r = httpx.post(f"https://api.groq.com/openai/v1/{path}", timeout=180, **kw,
                   headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})
    r.raise_for_status()
    return r.json()


def transcribe(video, tmp):
    audio = f"{tmp}/audio.mp3"  # ~0.25 MB per minute; Groq's limit is 100 MB
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", audio],
                   check=True)
    return groq("audio/transcriptions", data={"model": env("GROQ_STT_MODEL", "whisper-large-v3")},
                files={"file": ("audio.mp3", Path(audio).read_bytes(), "audio/mpeg")})["text"].strip()


PROMPT = """An intern filmed a product in our warehouse and described it out loud (Nepali, English or a mix).
It will be sold on our gift shop website. The transcript comes from speech recognition and may contain
mistakes, especially in numbers.

Transcript: {t}

Reply with only a JSON object with these keys, values in English:
- product_name: short shop title
- description: under 200 characters; quality, material, size, use. Only facts from the transcript or photo.
- categories: list of 1-3 occasions this gift suits, only from: {cats}
- price: selling price as a whole number, 0 if not said
- purchase_price: purchase/cost price as a whole number, 0 if not said
- quantity: units in stock, 1 if not said
- meta_word: comma-separated search keywords, under 200 characters
- meta_description: one-sentence search-result description, under 160 characters"""


def number(v):
    """First number in a string like "Rs. 1,500" -> 1500 (int when whole); None if there isn't one."""
    m = re.search(r"\d[\d,]*(\.\d+)?", str(v))
    if not m:
        return None
    x = float(m[0].replace(",", ""))
    return int(x) if x.is_integer() else x


def normalize(raw):
    """LLM output -> clean product dict. Lenient: unknown values become 0/empty for the intern to fill in."""
    allowed = {c.lower(): c for c in categories()}
    cats = [allowed[c.lower()] for c in raw.get("categories") or [] if isinstance(c, str) and c.lower() in allowed]
    text = lambda k: str(raw.get(k) or "").strip()
    return {"product_name": text("product_name") or "?",
            "description": textwrap.shorten(text("description"), DESC_MAX, placeholder="..."),
            "categories": list(dict.fromkeys(cats))[:3],
            "price": number(raw.get("price")) or 0,
            "purchase_price": number(raw.get("purchase_price")) or 0,
            "quantity": int(number(raw.get("quantity")) or 1),
            "meta_word": text("meta_word")[:255],
            "meta_description": text("meta_description")[:500]}


def extract(transcript, photo):
    img = base64.standard_b64encode(Path(photo).read_bytes()).decode()
    prompt = PROMPT.format(t=transcript or "(no speech heard)", cats=", ".join(categories()))
    # same call shape as Sanchar's app/services/vision.py, which runs this model in production
    r = groq("chat/completions", json={
        "model": env("GROQ_MODEL", "qwen/qwen3.8-27b"),
        "temperature": 0.2,
        "max_completion_tokens": 2000,  # room for a reasoning model's thinking before the JSON
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}}]}]})
    d = normalize(parse_json(r["choices"][0]["message"]["content"] or ""))
    d["transcript"] = transcript  # kept internally, never posted
    return d


def parse_json(content):
    """JSON object from a model answer; tolerates a <think> block, ``` fences or text around it."""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)
    found = re.search(r"\{.*\}", content, re.S)
    data = json.loads(found[0]) if found else None
    if not isinstance(data, dict):
        raise RuntimeError("the model's answer had no product details; please send the video again")
    return data


def process(p):
    pid, tmp = p["id"], tempfile.mkdtemp()
    try:
        video = f"{tmp}/clip"
        download(p["media_id"], video)
        frames = pick_frames(video, tmp)
        if not frames:
            raise Reply("no frames found in the video")
        transcript = transcribe(video, tmp)
        image_path(pid, 1).parent.mkdir(parents=True, exist_ok=True)
        for n, f in enumerate(frames, 1):
            cutout(f, image_path(pid, n))
        d = extract(transcript, image_path(pid, 1))
        d["n_images"] = len(frames)
        d["images"] = list(range(1, min(len(frames), OK_IMAGES) + 1))
        # ponytail: no confirmation step for now (Sanchar only forwards documents, so "ok"/"thik xa" never arrive);
        # straight to 'approved' = kept for `python app.py publish`. Restore status 'review' to bring it back.
        q("UPDATE products SET data=?, status='approved' WHERE id=?", json.dumps(d), pid)
        show(p["sender"], pid)
        send_text(p["sender"], f"product_id {pid} saved. It goes to the website with the next publish.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


work = threading.Event()


def fail(p, reason):
    q("UPDATE products SET status='failed', error=? WHERE id=?", reason[:500], p["id"])
    try:
        send_text(p["sender"], f"product_id {p['id']} failed ({reason}). Please send the video again.")
    except Exception:
        log.exception("could not notify")


def run_job(pid):
    """Runs in a child process, so rembg's RAM goes back to the server when the job ends."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = q("SELECT * FROM products WHERE id=?", pid)[0]
    try:
        process(p)
    except Exception as e:
        log.exception("product %s failed", pid)
        fail(p, str(e) or repr(e))


def run_next():
    rows = q("SELECT * FROM products WHERE status='queued' ORDER BY id LIMIT 1")
    if not rows:
        return False
    p = rows[0]
    q("UPDATE products SET status='processing' WHERE id=?", p["id"])
    child = multiprocessing.get_context("spawn").Process(target=run_job, args=(p["id"],))
    child.start()
    child.join()
    if q("SELECT status FROM products WHERE id=?", p["id"])[0]["status"] == "processing":
        # child died without recording anything, e.g. killed for using too much memory
        fail(p, f"processing crashed (exit code {child.exitcode}), probably out of memory")
    return True


def worker():
    q("UPDATE products SET status='queued' WHERE status='processing'")  # resume after a restart
    while True:
        if not run_next():
            work.wait(60)
            work.clear()


# ---------- the details block ----------
def block(pid, d, created):
    return "\n".join([
        f"product_id: {pid}",
        f"product_name: {d['product_name']}",
        f"description: {d['description']}",
        f"categories: {', '.join(d['categories'])}",
        f"images: {', '.join(f'image-{n}' for n in d['images'])}",
        f"price: {d['price']}",
        f"purchase_price: {d['purchase_price']}",
        f"quantity: {d['quantity']}",
        f"created-date: {created}"])


def parse_block(text):
    """Pasted block -> {field: value}, or None if there's no product_id. Accepts ':' or '=', trailing commas."""
    f, key = {}, None
    for line in text.splitlines():
        m = KEY.search(line)
        if m:
            key = m[1].lower().replace("-", "_")
            f[key] = m[2]
        elif key and line.strip():
            f[key] += " " + line.strip()  # description wrapped onto more lines
    f = {k: v.strip().rstrip(",").strip() for k, v in f.items()}
    pid = re.search(r"\d+", f.get("product_id", ""))
    return f | {"product_id": pid[0]} if pid else None  # no usable product_id = not a block


def apply_edit(p, f):
    """Validate pasted fields against the stored product; missing fields keep their old value."""
    d = json.loads(p["data"])
    if "product_name" in f:
        if not f["product_name"]:
            raise Reply("product_name is empty.")
        d["product_name"] = f["product_name"]
    if "description" in f:
        if len(f["description"]) > DESC_MAX:
            raise Reply(f"description is {len(f['description'])} characters, max {DESC_MAX}.")
        d["description"] = f["description"]
    if "images" in f:
        nums = list(dict.fromkeys(int(n) for n in re.findall(r"image\s*-?\s*(\d+)", f["images"], re.I)))
        if not nums or any(not 1 <= n <= d["n_images"] for n in nums):
            raise Reply(f"images must be from image-1 to image-{d['n_images']}.")
        d["images"] = nums
    if "categories" in f:
        allowed = {c.lower(): c for c in categories()}
        names = [c.strip() for c in f["categories"].split(",") if c.strip()]
        if not names or any(c.lower() not in allowed for c in names):
            raise Reply("categories must be from: " + ", ".join(allowed.values()))
        d["categories"] = list(dict.fromkeys(allowed[c.lower()] for c in names))
    for key, lo in (("price", 1), ("purchase_price", 0), ("quantity", 0)):
        if key in f:
            v = number(f[key])
            if v is None or v < lo or (key == "quantity" and not isinstance(v, int)):
                raise Reply(f"{key} must be a number of at least {lo}.")
            d[key] = v
    return d


def find(pid, statuses, sender=None):
    rows = q("SELECT * FROM products WHERE id=?", int(pid))
    if not rows or (sender and rows[0]["sender"] != sender):
        raise Reply(f"product_id {pid} not found.")
    if rows[0]["status"] not in statuses:
        raise Reply(f"product_id {pid} is already '{rows[0]['status']}'.")
    return rows[0]


def show(to, pid):
    """Send the chosen images (captioned image-N) then the details block; returns the block's message id."""
    p = q("SELECT * FROM products WHERE id=?", pid)[0]
    d = json.loads(p["data"])
    for n in d["images"]:
        send(to, {"type": "image", "image": {"id": upload_media(image_path(pid, n)), "caption": f"image-{n}"}})
    return send_text(to, block(pid, d, p["created"]))


# ---------- conversations ----------
def intern_text(frm, text, ctx):
    f = parse_block(text)
    if f:
        p = find(re.search(r"\d+", f["product_id"])[0], ("review",), frm)
        d = apply_edit(p, f)
    else:
        m = re.fullmatch(r"\s*(ok|okay|thik\s*xa)\W*(\d+)?\W*", text, re.I)
        if not m:
            raise Reply(HELP)
        if m[2]:
            p = find(m[2], ("review",), frm)
        else:
            rows = q("SELECT * FROM products WHERE sender=? AND status='review' ORDER BY id", frm)
            hit = [r for r in rows if r["review_msg"] == ctx] or rows
            if len(hit) != 1:
                raise Reply("Several products are waiting. Reply 'ok <product_id>'." if hit
                            else "Nothing is waiting for review.")
            p = hit[0]
        d = json.loads(p["data"])
        d["images"] = d["images"][:OK_IMAGES]
    missing = [k for k in ("price", "categories") if not d[k]]  # the website requires both
    if missing:
        raise Reply(f"product_id {p['id']}: {' and '.join(missing)} missing. Copy the details, fill it in, send back.")
    if q("UPDATE products SET data=?, status='verify' WHERE id=? AND status='review' RETURNING id",
         json.dumps(d), p["id"]):
        show(verifier(), p["id"])
        send_text(frm, f"product_id {p['id']}: final check above. Paste it back with 'thik xa' to approve."
                  if verifier() == frm else f"product_id {p['id']} sent for verification.")


def verifier_text(frm, text):
    if not APPROVE.search(text):
        raise Reply("Paste the product details and write 'thik xa' to post it.")
    f = parse_block(APPROVE.sub("", text))
    if not f:
        raise Reply("Paste the product details block together with 'thik xa'.")
    # 'approved' too: lets the verifier fix a product the website rejected at publish time
    p = find(re.search(r"\d+", f["product_id"])[0], ("verify", "approved"))
    d = apply_edit(p, f)  # verifier may fix things too
    if not env("WEBSITE_API"):  # local testing: keep it, post later with `python app.py publish`
        q("UPDATE products SET data=?, status='approved' WHERE id=?", json.dumps(d), p["id"])
        send_text(frm, f"product_id {p['id']} approved and saved. It goes to the website when publishing is on.")
        return
    if not q("UPDATE products SET data=?, status='posting' WHERE id=? AND status IN ('verify', 'approved') "
             "RETURNING id", json.dumps(d), p["id"]):
        return
    try:
        url = post_to_website(p["id"], d)
    except Exception:
        q("UPDATE products SET status='verify' WHERE id=?", p["id"])
        raise
    q("UPDATE products SET status='posted' WHERE id=?", p["id"])
    send_text(frm, f"product_id {p['id']} is live: {url}")


def website(method, path, **kw):
    """Call utsavupahar's /api/bot endpoints (app/Http/Controllers/BotProductController.php)."""
    import httpx
    r = httpx.request(method, f"{os.environ['WEBSITE_API'].rstrip('/')}/{path}", timeout=120, **kw,
                      headers={"Accept": "application/json", "Authorization": f"Bearer {os.environ['WEBSITE_TOKEN']}"})
    if r.status_code == 422:  # Laravel validation, e.g. "The product name has already been taken."
        raise Reply("Website rejected it: " + " ".join(m for v in r.json().get("errors", {}).values() for m in v))
    r.raise_for_status()
    return r.json()


def categories():
    # ponytail: fixed list while testing locally; publish rejects any category the live site doesn't have
    return website("GET", "categories") if env("WEBSITE_API") else DEFAULT_CATEGORIES


def post_to_website(pid, d):
    """Photos go as file uploads, like the admin form, so the website needs no access to the bot's storage."""
    keys = ("product_name", "description", "price", "purchase_price", "quantity", "meta_word", "meta_description")
    data = {k: str(d[k]) for k in keys} | {"categories[]": d["categories"]}
    files = [("images[]", (f"image-{n}.jpg", image_path(pid, n).read_bytes(), "image/jpeg")) for n in d["images"]]
    return website("POST", "products", data=data, files=files)["url"]


def publish():
    """`python app.py publish`: post every product approved while no website was connected."""
    if not env("WEBSITE_API"):
        raise SystemExit("Set WEBSITE_API and WEBSITE_TOKEN first.")
    for p in q("SELECT * FROM products WHERE status='approved' ORDER BY id"):
        try:
            url = post_to_website(p["id"], json.loads(p["data"]))
        except Exception as e:  # stays 'approved'; verifier can fix it by pasting the block + "thik xa"
            print(f"product_id {p['id']}: FAILED - {e}")
            continue
        q("UPDATE products SET status='posted' WHERE id=?", p["id"])
        print(f"product_id {p['id']}: {url}")


def numbers(var):
    return {n.strip().lstrip("+") for n in env(var, "").split(",") if n.strip()}


def verifier():
    return next(iter(numbers("VERIFIER_NUMBER")))


def awaiting_approval(text):
    f = parse_block(APPROVE.sub("", text))
    pid = f and re.search(r"\d+", f["product_id"])
    rows = pid and q("SELECT status FROM products WHERE id=?", int(pid[0]))
    return bool(rows) and rows[0]["status"] in ("verify", "approved")


def handle(m):
    frm, typ = m["from"], m["type"]
    is_verifier, is_intern = frm in numbers("VERIFIER_NUMBER"), frm in numbers("INTERN_NUMBERS")
    if typ == "text" and is_verifier:
        text = m["text"]["body"]
        # one number can be both: block + "thik xa" for a product waiting for approval = the verifier's step
        if not is_intern or (APPROVE.search(text) and awaiting_approval(text)):
            return verifier_text(frm, text)
    if not is_intern:
        return  # strangers are ignored
    if typ == "document":
        doc = m["document"]
        if not doc.get("mime_type", "").startswith("video/"):
            raise Reply("That isn't a video. " + HELP)
        rows = q("INSERT OR IGNORE INTO products(sender, media_id) VALUES(?, ?) RETURNING id", frm, doc["id"])
        if rows:
            pid = rows[0]["id"]
            ahead = q("SELECT count(*) n FROM products WHERE status IN ('queued','processing') AND id<?", pid)
            send_text(frm, f"Got it. product_id {pid} queued ({ahead[0]['n']} ahead).")
            work.set()
    elif typ == "video":
        raise Reply("Video was compressed by WhatsApp. Please send it again as a DOCUMENT.")
    elif typ == "text":
        intern_text(frm, m["text"]["body"], m.get("context", {}).get("id"))


def safe_handle(m):
    try:
        handle(m)
    except Reply as e:
        send_text(m["from"], str(e))
    except Exception:
        log.exception("message failed: %s", m)
        send_text(m["from"], "Something went wrong. Please try again.")


PAGES = {"/privacy": "privacy.html", "/terms": "terms.html"}


class Hook(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        page = PAGES.get(url.path.rstrip("/"))
        if page:  # privacy policy / terms, linked from the Meta app settings
            return self.reply(200, (Path(__file__).parent / page).read_text(encoding="utf-8"), "text/html")
        qs = parse_qs(url.query)  # otherwise: Meta's one-time webhook verification
        ok = hmac.compare_digest(qs.get("hub.verify_token", [""])[0], os.environ["WA_VERIFY_TOKEN"])
        self.reply(200, qs.get("hub.challenge", [""])[0]) if ok else self.reply(403)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        sig = "sha256=" + hmac.new(os.environ["WA_APP_SECRET"].encode(), body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, self.headers.get("X-Hub-Signature-256", "")):
            return self.reply(403)
        self.reply(200)  # answer Meta fast; work happens in threads / the queue
        for entry in json.loads(body).get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                for s in value.get("statuses", []):
                    if s.get("status") == "failed":  # e.g. 131047: verifier's 24h window closed
                        log.warning("send to %s failed: %s", s.get("recipient_id"), s.get("errors"))
                for m in value.get("messages", []):
                    log.info("message from %s: %s", m.get("from"), m.get("type"))
                    threading.Thread(target=safe_handle, args=(m,), daemon=True).start()

    def reply(self, code, text="", ctype="text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(text.encode())))
        self.end_headers()
        self.wfile.write(text.encode())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    q(SCHEMA)
    if sys.argv[1:] == ["publish"]:
        raise SystemExit(publish())
    threading.Thread(target=worker, daemon=True).start()
    host, port = env("HOST", "127.0.0.1"), int(env("PORT", "8080"))
    log.info("bot ready on %s:%s | interns %s | verifier %s | website %s", host, port,
             ",".join(numbers("INTERN_NUMBERS")) or "NONE", ",".join(numbers("VERIFIER_NUMBER")) or "NONE",
             env("WEBSITE_API") or "off (approved products are kept for `publish`)")
    ThreadingHTTPServer((host, port), Hook).serve_forever()
