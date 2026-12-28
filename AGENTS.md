# Repository Guidelines

## Build and verification commands

- CPU single-frame / live binary (macOS or Linux; add `-fopenmp` on Linux, `-DACG_SCENE_LHF=1` for 4-glass + 4-LED):
  ```sh
  clang++ -O3 -std=c++17 -Wall -Wextra -x c++ render.cu -o /tmp/render_cpu
  ```
- CUDA `sm_90` H100 build + static register/spill gate (`-DACG_SCENE_LHF=0` for overhead-lit, `1` for 4-glass + 4-LED):
  ```sh
  nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xptxas=-v -Xcompiler -fopenmp \
    -DACG_CUDA_MIN_BLOCKS=2 -DACG_CUDA_FAST_MATH=1 -DACG_SCENE_LHF=1 \
    render.cu -o /tmp/render_gpu -lrt 2> /tmp/ptxas_sm90.log
  python3 scripts/check_ptxas_budget.py --strict-unbudgeted /tmp/ptxas_sm90.log
  ```
- Live path-tracing launcher (auto-builds OpenMP CPU or CUDA `sm_90` binary):
  ```sh
  ./scripts/run_live_pt.sh mac --preset fast
  ./scripts/run_live_pt.sh h100 --scene lhf --res 1280x720 --bvh sah
  ```
- C++17 / CUDA-emulation regression suite under ASan and UBSan (run both default and `-DACG_SCENE_LHF=1` when touching shared rendering code):
  ```sh
  clang++ -O2 -std=c++17 -DACG_CUDA_EMU -fsanitize=address,undefined -Wall -Wextra \
    check_soft_intervals.cpp -o /tmp/check_tests && /tmp/check_tests
  ```
- Live physics, HTTP/MJPEG server, and `--live-pipe` protocol tests:
  ```sh
  ACG_LIVE_PT_BIN=/tmp/render_cpu python3 -m unittest -v test_live_physics.py
  ```
- 24x24 online PCA local-light tile sampler build:
  ```sh
  clang++ -O3 -std=c++17 -Wall -Wextra -I . -DACG_SCENE_LHF=1 -DACG_EDGE_LIGHT_GAIN=1.50f \
    pca_online/pca_tiles_local_24.cpp -o /tmp/pca_tiles_local_24
  ```

## Clean repository documentation rule

- Keep only `README.md` and `AGENTS.md` as tracked Markdown files in this repository.
- Store experimental logs, benchmark reports, figures, and scratch notes outside Git (for example `~/work/docs/acg-billiards-rendering/`). Do not commit AI logs or report dumps into `.agents/docs/` or `docs/`.

## GitHub PR workflow

- This is a personal/course GitHub repository where `main` is updated via pull requests.
- After focused verification, commit and push changes directly to a verified `origin` feature branch without asking for per-push confirmation.
- Under user authorization, agents may create, update, and merge PRs directly with `gh pr merge --merge` (avoid squash merges so co-author commit attribution and history stay intact).
- Before every commit, check staged files to exclude credentials, private data, local config, and build artifacts.
