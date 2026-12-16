# 0.8.3 release notes

- **Larger peer uploads.** Delta Proxy v1 now accepts up to 32 MiB of
  plaintext per request, up from 8 MiB. The provider accepts eight-digit
  plaintext lengths, so adding a screenshot to a large conversation can
  still use a small patch.
- **Longer baseline retention.** The default client cache grows from 32 to
  128 MiB and the provider cache from 64 to 256 MiB. Provider entries expire
  one hour after storage, up from 15 minutes. This covers a 30-minute polling
  interval when the baseline remains in the cache. Existing
  [cache settings](https://github.com/Randomizez/pycodex/blob/v0.8.3/docs/RUNTIME.md#delta-proxy-v1)
  still apply.

See the [0.8.2 release notes](https://github.com/Randomizez/pycodex/blob/v0.8.2/docs/RELEASE_0.8.2.md)
for previous changes.

## Upgrade

Upgrade both peer workspaces to use deltas above 8 MiB. The router can stay
on its current version.

```sh
python -m pip install --upgrade pycodex-ws==0.8.3
```

For a core-only installation, run

```sh
python -m pip install --upgrade python-codex==0.8.3
```
