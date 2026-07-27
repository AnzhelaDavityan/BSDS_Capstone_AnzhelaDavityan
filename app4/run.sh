#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Starting app4 backend on http://localhost:8003 ..."
cd "$SCRIPT_DIR/backend"
PYOPENGL_PLATFORM=egl python3 -m uvicorn main:app --host 0.0.0.0 --port 8003 --reload &
BACKEND_PID=$!

echo "Starting app4 frontend on http://localhost:5175 ..."
cd "$SCRIPT_DIR/frontend"
npm run dev &
FRONTEND_PID=$!

echo ""
echo "  Backend:  http://localhost:8003"
echo "  Frontend: http://localhost:5175"
echo ""
echo "Press Ctrl+C to stop both processes."

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" EXIT
wait
