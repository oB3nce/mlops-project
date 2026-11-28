.PHONY: image model-publish store-list release-check smoke smoke-endpoint

IMAGE ?= mlops-project-api:local
MODEL_VERSION ?= candidate

## Build the serving image only after the current model has a matching GO verdict.
image:
	uv run python -m mlops_project.serving_image
	docker build --progress=plain -f Dockerfile -t $(IMAGE) \
		--build-arg MODEL_VERSION="$(MODEL_VERSION)" .

## Publish the current model to the file-based store, refusing non-GO by default.
model-publish:
	uv run python -m mlops_project.model_store publish --version $(or $(VERSION),v1) \
		$(if $(FORCE),--force,)

## List stored model versions with their recorded gate verdicts.
store-list:
	uv run python -m mlops_project.model_store list

## Validate the rollout plan and confirm both referenced versions passed the gate.
release-check:
	uv run python -m mlops_project.model_store release-check

## Run the release smoke checks against a model-store version in-process.
smoke:
	uv run python -m mlops_project.smoke --version $(or $(VERSION),v2)

## Run the release smoke checks against a deployed API endpoint.
smoke-endpoint:
	uv run python -m mlops_project.smoke --version $(or $(VERSION),v2) \
		--url "$(URL)"
