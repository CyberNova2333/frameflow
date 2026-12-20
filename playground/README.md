# FrameFlow Playground

This static workbench uses the production FrameFlow runtime and the two released GameSR model packages. GameFI interpolation weights are temporarily suspended from distribution and are not built into the site. Select an input resolution, model and backend, run 2× upscaling, and download the actual output. The original generated sample or local PNG/JPEG/WebP input stays in the browser. No backend service or user upload is involved.

Build from a clean source checkout:

    python3 scripts/build_playground.py --cache dist/model-cache --out dist/playground
    node tests/check_playground_models.mjs dist/playground
    python3 -m http.server 8765 --bind 127.0.0.1 --directory dist/playground

Create the output parent directory first. The model lock pins public Release archives; the builder verifies their sizes and digests before reading only known members. Never add weights, source training media, cache or generated website files to Git. Each model includes its original notices and provenance. Use --test-build only for a local uncommitted preview; it has no publishable source revision.

For real browser validation, install Playwright Core and Edge separately, then run:

    node tests/browser_playground.mjs http://127.0.0.1:8765

PLAYWRIGHT_MODULE may point to an existing Playwright Core entrypoint. TEST_WEBGPU_SOFTWARE=1 enables the browser's unsafe-WebGPU test option; record the actual adapter (which may be SwiftShader), and do not report this as physical GPU validation. The workbench itself does not enable or implement a CPU inference fallback.

Only the manual playground-pages.yml workflow deploys the site. Normal project and central documentation checks remain independent. Timings include one output readback, not video throughput or FPS. Images are proportionally fitted to the selected input size.

## Historical documentation entry pages

The complete playground artifact also contains three small, self-contained redirects. They preserve the original page and language on the central documentation site:

| Playground path | Documentation target |
| --- | --- |
| /docs/ | https://docs.cbnv.me/frameflow/docs/ |
| /en/ | https://docs.cbnv.me/frameflow/en/ |
| /en/docs/ | https://docs.cbnv.me/frameflow/en/docs/ |

With JavaScript enabled, the fixed destination receives the original query string and fragment, so existing search state and section links remain usable. Query parameters never select a destination. Each page has a canonical URL and a visible link; without JavaScript, a static refresh opens the same document without copying the query or fragment. Other unknown historical paths are not redirected.

The existing complete-site build and model checks validate these pages too. Publish them through playground-pages.yml together with the full playground and its source receipt; a directory containing only redirects is not a deployment artifact.

Code and the procedurally drawn original sample retain the project's software license and applicable additional terms; the model archives retain their original licensing and data provenance.
