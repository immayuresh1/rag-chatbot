.PHONY: install run test check eval compare calibrate up down
install:    ; uv sync
run:        ; uv run rag serve
test:       ; uv run pytest -q
check:      ; uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -q
eval:       ; uv run rag eval
compare:    ; uv run rag compare
calibrate:  ; uv run rag calibrate-cache
up:         ; docker compose up --build
down:       ; docker compose down
