#!/bin/bash
export HTTPS_PROXY=http://127.0.0.1:11080 HTTP_PROXY=http://127.0.0.1:11080
cd /home/share/user/lzx/kaggle/neurogolf-2026
echo "=== $(date) ==="
kaggle kernels list --competition neurogolf-2026 --sort-by dateRun 2>&1 | head -5
echo "---"
kaggle datasets list -s "neurogolf" --sort-by updated 2>&1 | head -3
