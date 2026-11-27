# png-squeeze

A lossless PNG re-encoder: it reads 8 screenshots (1280×720 RGBA) and writes
each one again as the smallest valid PNG it can, in a single run.

## How it works

For each image, in order:

1. **Decode** the input PNG to raw RGBA with an own decoder (no dependencies).
2. **Analyse** it: is it opaque? is it grey (R=G=B)? how many distinct colours
   (up to 256)? is there a single fully-transparent colour that no opaque
   pixel uses (a tRNS key)?
3. **Try every colour-type form** that can hold the pixels exactly:
   - palette (type 3) when there are at most 256 colours, in two entry orders
     (by count, by luminance), transparent entries first so the tRNS chunk
     stays short;
   - grey (type 0) or grey+alpha (type 4) when the image is grey;
   - RGB (type 2) plus a tRNS key when the single-key case applies;
   - RGBA (type 6) when nothing else fits.
4. **Try several per-row filter strategies** for each form (every fixed filter,
   the minimum-signed-sum heuristic, the fewest-distinct-pairs heuristic, and
   a brute-force choice that weighs each filter by its real zlib cost against
   the 32 KiB written before it), compress each at zlib level 6, and keep the
   smallest total (stream plus PLTE/tRNS chunk overhead).
5. **Re-compress the winner** at zlib level 9 under a few strategies/memLevels,
   and also with an own optimal-parse DEFLATE encoder (two-pass lazy LZ77
   with hash chains, per-block dynamic Huffman codes, fixed Huffman as the
   alternative). The optimal-parse stream is used only when it is smaller
   *and* inflates back byte-identical, so it can only help, never hurt.
6. **Write the PNG** with an own writer (IHDR/PLTE/tRNS/IDAT/IEND, CRC-32).

## Properties

- Lossless: every pixel's red, green, blue and alpha decode exactly,
  including fully-transparent pixels' colours. If an image ever fails to
  encode, the input file itself is copied through (a valid, if unscored,
  answer) so one odd image cannot sink the whole set.
- Deterministic: all effort is fixed by the work at hand (image size and
  stream size), never by the clock, randomness or the environment, so two
  runs write byte-identical files.
- Self-contained: Node built-ins only, no installs, no network. Runs as
  `node main.ts` (Node 22 strips the types natively) and reads
  `/input/<id>/image.png`, writing `/output/<id>/image.png`
  (`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the paths).

## Practice-set score

709,855 of 1,000,000 on the kit's practice set (all 8 instances exact,
passed=1), in ~33 s wall locally. The house baseline (fixed-paeth) scores
420,399; the scale compressor scores 666,667 by construction.
