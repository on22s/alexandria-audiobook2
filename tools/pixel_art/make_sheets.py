"""Turn Pixel Grove sprites into the PNG sheets that the page plays.

Art: Pixel Grove by goemon-labs, CC0 1.0, https://github.com/goemon-labs/pixel-grove

    python tools/pixel_art/make_sheets.py CACHE_DIR

Each upstream sprite is a JavaScript function that draws one frame. The page never gets that code.
This tool draws every frame of one whole loop in a headless browser without network and writes one
strip per picture: 64 pixels wide, frame below frame, first frame on top. It also rewrites the
rows of the sheets in app/static/vendor/provenance.json. Run it with app/env (it needs Pillow) and
Chrome, Edge or Chromium (AA2_TEST_BROWSER names one that is not on PATH).

To add a picture:
1. Find its key and batch in the upstream file llms.txt. Take the 16bit style.
2. Read the function. It is foreign code: it may only draw on its own canvas.
3. Add a row with the SHA-256 of the file that you read, run the tool, and add the picture to
   app/static/css/pixel-art.css. The tool prints the number of frames that the CSS needs.
"""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

from PIL import Image

COMMIT = '0e554122ea54a2168cdf63745cb6fd98db2e1a40'
STYLE = '16bit'
BOX = 64  # every picture of this style fits, so a slot keeps its size when its picture changes
LONGEST_LOOP = 120
# Upstream key: (batch, SHA-256 of the reviewed batch file).
PICTURES = {
    'archivist': (571, 'df1e370080034ae90740c5789a5242f43daaa56d06d917a249e9f7aba13adcc0'),
    'astronaut': (111, '7fe46174d1f79524231d77ee7f6f0b6ea6680f60a6af6b5e89c0984250e8a02b'),
    'audiocassette': (1541, '4f20821020621cce24cbbafd545f9f0279d64a01e3d7a37e214d03c9aced6eb8'),
    'bookshelf': (861, '1c1f005e436d5c1774a458c3391c9636d6b7e965facf969c4792a79aea486d4c'),
    'bread': (871, '57ef0df45271b14c3c3a71deaa730b6d151243675a3ca7a58f8fe5d1c332d5a8'),
    'campfire_night_vista': (3501, '2b248d70defcf223e423d7069615cba3e32355a34a6d8d0a5c23ee3db4707629'),
    'cuttrack': (681, '02ac9c08ac293cb2f2bf20782fded222d2ad0c67af2ce129baf20181b481f83b'),
    'cyber_city_skyline': (2691, '08375f806a774b0b742dd9c22c0b662515bfab481ce61d3ba421e0261739c728'),
    'datarain': (2391, 'ffde74eac9afa4e000b0d3fca59d7911465c040236df9be1dddabe394193736f'),
    'deep_thinking': (3911, '18906de872642a93e4b79c2e6c03d5fd4942b7bd3d7e65a2a8981f2f8b2c1d99'),
    'detective': (141, 'd37afeceb8ac98999dd9d911a98cd2f2f893ffb252e9a1cfcde5ee0114d24854'),
    'engawa_veranda': (3081, '091597febe6f580a0a0d44b95cb119ed05e15a3d9af36585f0622023ffcce9ce'),
    'fjord_emerald_bay': (3511, 'b94a492186f347ad08e12318a4ed3a8d93574f30feaf3d06820feda9b427dd52'),
    'gramophone': (91, 'c65e55dcb708d5ba05c950b846021619f335d445877f9f54f65d5a2783019473'),
    'headphones': (71, '5847c9c2e9e2beb42833ee490d66941ec24c3faf1ba317992f897635ff7afb7e'),
    'masquerade': (741, '67e3440d1f69aab9b3a72d8c719497ee9c8bb6e6727eceab162b75cb7300305e'),
    'microphone': (121, 'aac0e83717e4a787c29b360beba6a84e7bdf8b3a87265dd575cd3ff28fa2fbf0'),
    'neonsign': (2861, '585cddc9f696d8ec6eadddb35ff05fa7eb9e3f9108cc0d6db4b3c9a8c5611155'),
    'owl': (141, 'd37afeceb8ac98999dd9d911a98cd2f2f893ffb252e9a1cfcde5ee0114d24854'),
    'questcomplete': (2291, '0eeb0bd823d418e2ae26d058daea56c0600162e763117138cd4b17e6247421ed'),
    'rainy_cafe_window': (3511, 'b94a492186f347ad08e12318a4ed3a8d93574f30feaf3d06820feda9b427dd52'),
    'recordshelf': (2861, '585cddc9f696d8ec6eadddb35ff05fa7eb9e3f9108cc0d6db4b3c9a8c5611155'),
    'save': (1091, '8f24cd4c56835b17410173c6b8ddc4cb197aa298a620ab06b41a8e0b05b08b56'),
    'scallion': (1121, 'a9359abfe39ee604e08959cfd2d282ae9e010137140e482ee7cc8e2c9e872d82'),
    'sleeper_train_night': (3511, 'b94a492186f347ad08e12318a4ed3a8d93574f30feaf3d06820feda9b427dd52'),
    'sleepstatus': (1791, '13a76ff5aee377a75d97c0cfe732b65ab6758c648aad0826238745c77a6293ea'),
    'soundconsole': (3761, '62bc287c434ff550958d29fdfca0298caf322855e6747020f04ce22b1a05d803'),
    'steamtrain': (211, '4a1309ab8ebd9bdeeb7b1cde2cc165726e3d99149d00b2b1ca5d965b697bdc7e'),
    'storybook': (391, 'ec5373ec03d6989da2eaa4a6b734954a2d735c835a0baf7748a14e1929e27f40'),
    'subtitles': (1891, '4b1c362c9b0d97d734799e256f2adc35dafec9151c0610f53cee409ce6c65d32'),
    'synthesizer': (3701, 'f1de5eb532fe23eee192f13613a283bac032c58bd7e3cfab8a55e8b55cd5e64d'),
    'terminal': (2091, '80aa62cb71bdc9d1e5f10d42662f94c42ede1889980e9cfe17f97a6878828424'),
    'train_window_coast': (3501, '2b248d70defcf223e423d7069615cba3e32355a34a6d8d0a5c23ee3db4707629'),
    'trophy': (131, 'cbd1e15d5ba1d8f139bafc8169f3f2cad3a9b576883345a93c9d3b52832573cd'),
    'typewriter': (381, '741d499b13279fa60afae2a55436d46e31354f920e2a57a7cb40c8362cd5651b'),
}
VENDOR = Path(__file__).resolve().parents[2] / 'app/static/vendor'
FOLDER = VENDOR / f'pixel-grove-{COMMIT[:7]}'

PAGE = '''<!DOCTYPE html><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'">
<script>const sprites = {%s};</script>
<script>
const result = {};
for (const [key, draw] of Object.entries(sprites)) {
    const frames = [];
    for (let i = 0; i < %d; i++) { frames.push(draw(i).toDataURL('image/png').split(',')[1]); }
    result[key] = frames;
}
const out = document.createElement('pre');
out.id = 'frames';
out.textContent = JSON.stringify(result);
document.documentElement.append(out);
</script>'''


def get_url(path):
    return f'https://raw.githubusercontent.com/goemon-labs/pixel-grove/{COMMIT}/{path}'


def get_source_path(batch):
    return f'collection/{batch}-{STYLE}.js'


def ensure_file(cache, path):
    """Return the file at the pinned commit, downloading it into the cache once."""
    target = cache / COMMIT / path
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(get_url(path), timeout=60) as response:
            target.write_bytes(response.read())
    return target.read_bytes()


def get_sprite_code(source, key):
    """Cut one sprite function out of `window.pixelBatch("N-style", [function(){...}, ...]);`."""
    body = '\n' + source.split('[', 1)[1].lstrip()
    found = [part for part in body.split('\nfunction(){\n') if f'return {key}_{STYLE};' in part]
    if len(found) != 1:
        raise RuntimeError(f'{key}: {len(found)} functions found')
    return re.sub(r'\},?\s*(\]\);)?\s*$', '', found[0].rstrip())


def find_browser():
    names = [os.environ.get('AA2_TEST_BROWSER'), 'google-chrome', 'google-chrome-stable', 'chromium',
             'chromium-browser', 'msedge', 'chrome']
    for name in names:
        if name and shutil.which(name):
            return shutil.which(name)
    raise RuntimeError('Chrome, Edge or Chromium is needed; set AA2_TEST_BROWSER')


def render_frames(codes):
    """Draw LONGEST_LOOP * 2 frames of each sprite; the browser has no network and no other page."""
    sprites = ',\n'.join(f'{json.dumps(key)}: (function(){{\n{code}\n}})()' for key, code in codes.items())
    with tempfile.TemporaryDirectory(prefix='pixel-art-') as folder:
        page = Path(folder) / 'draw.html'
        page.write_text(PAGE % (sprites, LONGEST_LOOP * 2), encoding='utf-8')
        done = subprocess.run(
            [find_browser(), '--headless=new', '--disable-gpu', '--no-first-run', '--disable-background-networking',
             '--host-resolver-rules=MAP * ~NOTFOUND', f'--user-data-dir={folder}/profile', '--dump-dom', page.as_uri()],
            capture_output=True, encoding='utf-8', errors='replace', timeout=120)
    match = re.search(r'<pre id="frames">(.*?)</pre>', done.stdout, re.S)
    if not match:
        raise RuntimeError(f'The browser drew nothing ({done.returncode}): {done.stderr[-1000:]}')
    return {key: [Image.open(io.BytesIO(base64.b64decode(frame))).convert('RGBA') for frame in frames]
            for key, frames in json.loads(match[1]).items()}


def get_loop(key, frames):
    """Return the frames of one whole loop: the last one is followed by the first one again."""
    pixels = [frame.tobytes() for frame in frames]
    for length in range(1, LONGEST_LOOP + 1):
        if pixels[length:] == pixels[:-length]:
            return frames[:length]
    raise RuntimeError(f'{key}: no loop within {LONGEST_LOOP} frames')


def get_sheet(key, frames):
    """Stack the frames in 64 x 64 boxes, all moved by the same offset so that nothing jumps."""
    boxes = [box for frame in frames if (box := frame.getbbox())]
    left, top = min(box[0] for box in boxes), min(box[1] for box in boxes)
    width, height = max(box[2] for box in boxes) - left, max(box[3] for box in boxes) - top
    if max(width, height) > BOX:
        raise RuntimeError(f'{key}: {width} x {height} pixels do not fit into {BOX}')
    sheet = Image.new('RGBA', (BOX, BOX * len(frames)))
    for index, frame in enumerate(frames):
        sheet.paste(frame.crop((left, top, left + width, top + height)),
                    ((BOX - width) // 2, (BOX - height) // 2 + BOX * index))
    return sheet


def get_png(sheet):
    """Encode without loss: these sprites use far fewer than 256 colours."""
    colours = [colour for _, colour in sorted(sheet.getcolors(256), reverse=True)]
    index = {bytes(colour): number for number, colour in enumerate(colours)}
    raw = sheet.tobytes()
    image = Image.frombytes('P', sheet.size, bytes(index[raw[i:i + 4]] for i in range(0, len(raw), 4)))
    image.putpalette([value for colour in colours for value in colour[:3]])
    buffer = io.BytesIO()
    image.save(buffer, 'PNG', optimize=True, transparency=bytes(colour[3] for colour in colours))
    return buffer.getvalue()


def save_provenance(files):
    path = VENDOR / 'provenance.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    rows = [row for row in data['assets'] if not row['file'].startswith('pixel-grove-')]
    rows += [{'file': f'{FOLDER.name}/{name}', 'url': get_url(source), 'bytes': len(content),
              'sha256': hashlib.sha256(content).hexdigest()} for name, (source, content) in files.items()]
    data['assets'] = sorted(rows, key=lambda row: row['file'])
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cache = Path(sys.argv[1])
    codes = {}
    for key, (batch, digest) in PICTURES.items():
        source = ensure_file(cache, get_source_path(batch))
        if hashlib.sha256(source).hexdigest() != digest:
            raise RuntimeError(f'{key}: batch {batch} is not the reviewed file')
        codes[key] = get_sprite_code(source.decode('utf-8'), key)
    files = {'LICENSE': ('LICENSE', ensure_file(cache, 'LICENSE'))}
    for key, frames in render_frames(codes).items():
        loop = get_loop(key, frames)
        files[f'{key}.png'] = (get_source_path(PICTURES[key][0]), get_png(get_sheet(key, loop)))
        print(f'{key}: {len(loop)} frames, {len(files[f"{key}.png"][1])} bytes')
    FOLDER.mkdir(exist_ok=True)
    for name, (_, content) in files.items():
        (FOLDER / name).write_bytes(content)
    save_provenance(files)
    print(f'{sum(len(content) for _, content in files.values())} bytes in {FOLDER}')


if __name__ == '__main__':
    main()
