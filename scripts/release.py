"""GitHub runner side of the Yeolo production SSM protocol (shared by BE and AI)."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

ENV = os.environ


def ssm(operation, **payload):
    # CLI v2 can read a parameter file twice. Use a private, seekable file.
    with tempfile.NamedTemporaryFile(mode="w", dir=os.getenv("RUNNER_TEMP")) as request:
        json.dump(payload, request)
        request.flush()
        result = subprocess.run(
            [
                "aws",
                "ssm",
                operation,
                "--cli-input-json",
                "file://" + request.name,
                "--output",
                "json",
            ],
            text=True,
            capture_output=True,
            check=False,
            timeout=45,
        )
    if result.returncode:
        if (
            operation == "get-command-invocation"
            and "InvocationDoesNotExist" in result.stderr
        ):
            return {"Status": "Pending"}
        raise SystemExit(
            f"SSM {operation} failed. Check the role, region and resource names."
        )
    return json.loads(result.stdout)


def settings(prefix):
    return {
        k.removeprefix(prefix): v for k, v in ENV.items() if k.startswith(prefix) and v
    }


def publish(service):
    if ENV["MODE"] not in ("prepare", "deploy", "auto") or not re.fullmatch(
        "sha256:[0-9a-f]{64}", ENV["DIGEST"]
    ):
        raise SystemExit("Invalid release request")
    prefix = f"/yeolo/prod/{service}/"
    if ENV["SSM_PARAMETER_PREFIX"] != prefix:
        raise SystemExit("Check SSM_PARAMETER_PREFIX")
    app = settings("APP_")
    required = {
        "be": "GOOGLE_CLIENT_ID GOOGLE_CLIENT_SECRET GOOGLE_MAPS_API_KEY GOOGLE_STATIC_MAPS_API_KEY GOOGLE_STATIC_MAPS_SIGNING_SECRET MY_REAL_TRIP_API_KEY SHARE_LINK_BASE_URL",
        "ai": "GEMINI_API_KEY ABTO_CALLING_KEY GOOGLE_MAPS_API_KEY ABTO_GATEWAY_BASE_URL",
    }
    missing = set(required[service].split()) - app.keys()
    if missing:
        raise SystemExit("Missing production settings: " + ", ".join(sorted(missing)))
    # AppleOAuthClient accepts the single-line PKCS#8 body or PEM without newlines.
    if "APPLE_PRIVATE_KEY" in app:
        app["APPLE_PRIVATE_KEY"] = "".join(
            app["APPLE_PRIVATE_KEY"].replace("\\r", "").replace("\\n", "").splitlines()
        )
    values = {prefix + "environment": app}
    if service == "be":
        if ENV["SSM_COMMON_PARAMETER_PREFIX"] != "/yeolo/prod/common/":
            raise SystemExit("Check SSM_COMMON_PARAMETER_PREFIX")
        common = settings("COMMON_")
        if len(common) != 5 or common.get("YEOLO_PROD_DDL_AUTO") != "validate":
            raise SystemExit("Check DB, JWT, shared key and DDL (validate) settings")
        values["/yeolo/prod/common/environment"] = common

    values[prefix + "release"] = {
        "digest": ENV["DIGEST"],
        "mode": ENV["MODE"],
        "service": service,
        "actor": ENV["GITHUB_ACTOR"],
        "token": ENV["GH_TOKEN"],
        "issued": int(time.time()),
    }
    encoded = {
        k: json.dumps(v, separators=(",", ":"), ensure_ascii=False)
        for k, v in values.items()
    }
    for name, value in encoded.items():
        if len(value.encode()) > 4096 or "{{" in value:
            raise SystemExit(f"Invalid Standard parameter size or syntax for {name}")
    for name, value in encoded.items():
        ssm(
            "put-parameter",
            Name=name,
            Value=value,
            Type="SecureString",
            Tier="Standard",
            Overwrite=True,
        )
    # Bind the command to the exact ordered payload, even if a later job overwrites a parameter.
    return "sha256:" + hashlib.sha256("\n".join(encoded.values()).encode()).hexdigest()


def main(service):
    if (
        service not in ("be", "ai")
        or ENV["SSM_DOCUMENT_NAME"] != f"Yeolo-Prod-{service.upper()}"
    ):
        raise SystemExit("Invalid service or SSM document")
    params = {"Action": ["check"]}
    if ENV["MODE"] != "check":
        params = {"Action": ["deploy"], "Digest": [publish(service)]}
    node = ENV["SSM_INSTANCE_ID"]
    command = ssm(
        "send-command",
        DocumentName=ENV["SSM_DOCUMENT_NAME"],
        DocumentVersion="1",
        InstanceIds=[node],
        Parameters=params,
        TimeoutSeconds=60,
    )["Command"]["CommandId"]
    print(f"SSM {ENV['MODE']} {service} {command}", flush=True)
    deadline = time.monotonic() + 690
    while time.monotonic() < deadline:
        time.sleep(5)
        response = ssm("get-command-invocation", CommandId=command, InstanceId=node)
        status = response["Status"]
        if status == "Success":
            if "YEOLO_STAGED" in response.get("StandardOutputContent", ""):
                print(
                    "::notice::Initial release staged. No containers started. Complete database setup and first start on Lightsail."
                )
            else:
                print(f"{service} {ENV['MODE']} succeeded")
            return
        if status not in ("Pending", "InProgress", "Delayed"):
            raise SystemExit(f"SSM {status}. Inspect command {command} in Seoul.")
    raise SystemExit(f"SSM status unknown. Inspect command {command} before retrying.")


if __name__ == "__main__":
    main(sys.argv[1])
