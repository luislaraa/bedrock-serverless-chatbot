# Offline targets (install, lint, test, validate, build) never touch AWS.
# Targets under "Your AWS account" act on the account of your current AWS profile.

PYTHON ?= python3.12
VENV   ?= .venv
BIN    := $(VENV)/bin
STACK  ?= bicivento-chatbot
REGION ?= eu-west-1

.PHONY: help install lint format test coverage validate build local-health local-invalid local-chat \
        deploy seed upload-faq delete clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

$(BIN)/python:
	$(PYTHON) -m venv $(VENV)

install: $(BIN)/python  ## Create the virtualenv and install dev dependencies
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt

lint:  ## Ruff lint + format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## Auto-fix lint issues and format
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

test:  ## Run unit + integration tests (fully offline)
	$(BIN)/pytest

coverage:  ## Tests with coverage report
	$(BIN)/pytest --cov --cov-report=term-missing

validate:  ## sam validate + cfn-lint
	sam validate --lint --region $(REGION)

build: validate  ## sam build (dependencies from src/requirements.txt)
	sam build

# `sam local invoke` needs Docker. The health and invalid-body events are answered
# without calling AWS. local-chat DOES call Bedrock and DynamoDB in your account.
local-health: build  ## Invoke the chat function locally with GET /health
	sam local invoke ChatFunction -e events/health.json

local-invalid: build  ## Invoke locally with an invalid body (expects HTTP 400)
	sam local invoke ChatFunction -e events/chat_invalid.json

local-chat: build  ## Invoke locally with a chat message (uses REAL AWS resources; edit events/env.json first)
	sam local invoke ChatFunction -e events/chat.json

# ---- Your AWS account (costs money; see README "Cost notes") -----------------

deploy: build  ## Guided deploy into your account (asks for confirmation)
	sam deploy --guided

seed:  ## Load demo stations into the deployed Stations table
	$(BIN)/python scripts/seed_stations.py --stack-name $(STACK) --region $(REGION)

upload-faq:  ## Upload FAQ Markdown to the knowledge bucket (triggers the indexer)
	aws s3 sync data/faq/ s3://$$(aws cloudformation describe-stacks --stack-name $(STACK) --region $(REGION) \
		--query "Stacks[0].Outputs[?OutputKey=='KnowledgeBucketName'].OutputValue" --output text)/docs/ --region $(REGION)

delete:  ## Tear everything down: empties the FAQ bucket, then deletes the stack
	-BUCKET=$$(aws cloudformation describe-stacks --stack-name $(STACK) --region $(REGION) \
		--query "Stacks[0].Outputs[?OutputKey=='KnowledgeBucketName'].OutputValue" --output text); \
	if [ -n "$$BUCKET" ] && [ "$$BUCKET" != "None" ]; then aws s3 rm s3://$$BUCKET --recursive --region $(REGION); fi
	sam delete --stack-name $(STACK) --region $(REGION)

clean:  ## Remove build artefacts
	rm -rf .aws-sam .pytest_cache .ruff_cache .coverage htmlcov
