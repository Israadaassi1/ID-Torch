# PyTorch Studio AI — dev workflow (docs/10-devops-deployment.md §1).
# The only commands a new contributor needs.

COMPOSE := docker compose -f infra/compose.dev.yaml

.PHONY: up down logs ps build test seed api-shell fmt

up: ## Build (if needed) and start the full dev stack
	$(COMPOSE) up --build -d
	@echo "web  → http://localhost:3000"
	@echo "api  → http://localhost:8000/docs"
	@echo "mail → http://localhost:8025   minio → http://localhost:9001"

down: ## Stop the stack (keeps volumes)
	$(COMPOSE) down

clean: ## Stop the stack and delete volumes (fresh DB/objects)
	$(COMPOSE) down -v

logs: ## Tail all service logs
	$(COMPOSE) logs -f

ps: ## Show service status
	$(COMPOSE) ps

build: ## Rebuild images without starting
	$(COMPOSE) build

# Run the API test suite inside the api image against the compose services.
test: ## Run the backend test suite in a throwaway api container
	$(COMPOSE) run --rm \
		-e STUDIO_DATABASE_URL=postgresql+asyncpg://studio:studio@postgres:5432/studio \
		-e STUDIO_REDIS_URL=redis://redis:6379/0 \
		-e STUDIO_S3_ENDPOINT=http://minio:9000 \
		api pytest -q

api-shell: ## Open a shell in a throwaway api container
	$(COMPOSE) run --rm api /bin/sh
