.PHONY: image release-models model-publish store-list release-check smoke smoke-endpoint \
	kserve-image isvc-deploy isvc-canary canary-shift split-measure rollback \
	promote isvc-status isvc-health predictions-on api-down api-up request api-logs \
	predictions-head traffic traffic-drift drift-report drift-sample-size \
	drift-calibrate drift-policy drift-insufficient drift-impact drift-vs-contract \
	drift-open test-drift

IMAGE ?= mlops-project-api:local
MODEL_VERSION ?= candidate
ROLLOUT_IMAGE ?= kind.local/mlops-project-api:hw4

## Recreate the gated v1/v2 store as needed, then build the serving image.
image: release-models
	uv run python -m mlops_project.serving_image
	docker build --progress=plain -f Dockerfile -t $(IMAGE) \
		--build-arg MODEL_VERSION="$(MODEL_VERSION)" .

## Reproduce the two GO-gated versions and prepare the current v2 artifacts.
release-models:
	uv run python -m mlops_project.release_artifacts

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
		--url "$(URL)" $(if $(HOST),--host "$(HOST)",)

## Build and load the gate-verified API image, including both published versions.
kserve-image:
	$(MAKE) image IMAGE=$(ROLLOUT_IMAGE) MODEL_VERSION=v2
	kind load docker-image $(ROLLOUT_IMAGE) --name hw4-kserve

## Deploy the first published version as a KServe InferenceService.
isvc-deploy:
	kubectl apply -f k8s/inferenceservice.yaml
	uv run python -m mlops_project.kserve_rollout wait-ready

## Deploy v2 as a zero-traffic KServe canary.
isvc-canary:
	kubectl apply -f k8s/inferenceservice-canary.yaml
	uv run python -m mlops_project.kserve_rollout wait-ready

## Smoke-test the tagged candidate route before assigning canary traffic.
canary-shift:
	uv run python -m mlops_project.kserve_rollout shift

## Smoke-test the 10% v2 canary, then promote it to 100% traffic.
promote:
	uv run python -m mlops_project.kserve_rollout promote

## Send N prediction requests from a temporary pod inside the cluster.
split-measure:
	uv run python -m mlops_project.kserve_rollout measure --count $(or $(N),200)

## Set the canary traffic to zero and wait until v1 serves all requests.
rollback:
	uv run python -m mlops_project.kserve_rollout rollback

## Show KServe revisions and their current traffic shares.
isvc-status:
	uv run python -m mlops_project.kserve_rollout status

## Query the KServe gateway health endpoint with the InferenceService host.
isvc-health:
	uv run python -m mlops_project.kserve_rollout health

## Clear local request/prediction logs and restart the API with prediction logging enabled.
predictions-on:
	uv run python -m mlops_project.drift_monitor clear-logs
	docker compose up -d --force-recreate --wait api

## Stop or start the local Compose prediction API.
api-down:
	docker compose stop api

api-up:
	docker compose up -d --wait api

## Send one valid request; INVALID=MonthlyCharges makes it fail the contract.
request:
	uv run python -m mlops_project.drift_monitor request $(if $(INVALID),--invalid,)

## Show recent HTTP request-log rows.
api-logs:
	uv run python -m mlops_project.drift_monitor api-logs --limit $(or $(N),50)

## Show the prediction-log row count and recent predictions.
predictions-head:
	uv run python -m mlops_project.drift_monitor predictions-head --limit $(or $(N),20)

## Send N known-good held-out records; MIX=valid=9,violation=1 mixes 200s and 422s.
traffic:
	uv run python -m mlops_project.drift_monitor traffic \
		--count $(or $(N),200) --mix "$(MIX)"

## Send valid requests from the shifted, labeled held-out cohort.
traffic-drift:
	uv run python -m mlops_project.drift_monitor traffic-drift \
		--count $(or $(N),800) --seed $(or $(SEED),1)

## Compare logged traffic with a pinned or deliberately flawed reference.
drift-report:
	uv run python -m mlops_project.drift_monitor drift-report \
		--cohort $(or $(COHORT),reference) --count $(or $(N),800) \
		--reference $(or $(REFERENCE),pinned) --seed $(or $(SEED),1) \
		$(if $(IMPACT),--impact,)

## Compare K-S p-values and PSI at four sample sizes.
drift-sample-size:
	uv run python -m mlops_project.drift_monitor drift-sample-size

## Print the seeded good/drifted calibration grid.
drift-calibrate:
	uv run python -m mlops_project.drift_monitor drift-calibrate

## Validate drift.yaml and print its active policy.
drift-policy:
	uv run python -m mlops_project.drift_monitor drift-policy

## Prove that a 50-row window is rejected as insufficient.
drift-insufficient:
	uv run python -m mlops_project.drift_monitor drift-insufficient

## Compare labeled known-good and drifted prediction cohorts.
drift-impact:
	uv run python -m mlops_project.drift_monitor drift-impact \
		--count $(or $(N),800)

## Confirm the shifted cohort passes contract while PSI detects movement.
drift-vs-contract:
	uv run python -m mlops_project.drift_monitor drift-vs-contract

## Open the latest Evidently HTML report.
drift-open:
	uv run python -m mlops_project.drift_monitor drift-open

## Run focused tests for request/prediction logs and drift policy.
test-drift:
	uv run pytest tests/test_api.py tests/test_drift.py -v
