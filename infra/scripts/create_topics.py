"""Create every Kafka topic declared in contracts/topics.yaml (idempotent).

Kafka runs with auto.create.topics.enable=false, so this is the only way topics come to exist —
a topic that is not in the contract cannot be produced to.

    make topics                       # inside the repo, Kafka on 127.0.0.1:$KAFKA_PORT
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

from vnstock_common.contracts import load_registry

DURATION = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")


def to_ms(iso: str) -> int:
    if iso == "forever":
        return -1
    m = DURATION.match(iso)
    if not m:
        raise ValueError(f"unsupported duration {iso!r}")
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return (((d * 24 + h) * 60 + mi) * 60 + s) * 1000


def main() -> int:
    reg = load_registry()
    (topics_doc,) = reg.of_kind("TopicRegistry")
    defaults = topics_doc.spec["defaults"]
    for t in topics_doc.spec["topics"]:
        partitions = t.get("partitions", defaults["partitions"])
        retention = to_ms(t.get("retention", defaults["retention"]))
        cmd = [
            "docker", "compose", "exec", "-T", "kafka", "/opt/kafka/bin/kafka-topics.sh",
            "--bootstrap-server", "localhost:29092", "--create", "--if-not-exists",
            "--topic", t["name"], "--partitions", str(partitions),
            "--replication-factor", str(defaults.get("replication", 1)),
            "--config", f"retention.ms={retention}",
        ]  # fmt: skip
        print(f"→ {t['name']} (partitions={partitions}, retention.ms={retention})")
        if subprocess.run(cmd, check=False, env=os.environ).returncode != 0:  # noqa: S603
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
