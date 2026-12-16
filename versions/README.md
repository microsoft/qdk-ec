# vcpkg registry versions

This directory is the versions database for qdk-ec's vcpkg Git registry. Its
[`baseline.json`](baseline.json) selects the default package versions, and
[`q-/qodec.json`](q-/qodec.json) maps qodec versions to the matching port files
in Git history.

After changing [`../ports/`](../ports/), regenerate this metadata from the
repository root with `vcpkg x-add-version`, as described in
[`qodec/RELEASING.md`](../qodec/RELEASING.md#vcpkg-source-port). Commit the port
and its version metadata together.
