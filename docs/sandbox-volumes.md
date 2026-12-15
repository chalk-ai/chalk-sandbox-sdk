# Volumes in sandboxes

A Chalk volume is a versioned filesystem that outlives any one sandbox. Mount
one into a sandbox to give it files to work on, keep its output after it exits,
or share files between sandboxes.

Mounts are fixed when the sandbox starts. A running sandbox can't gain or drop a
mount: list its volumes when you create it.

## Mount a volume

Pass `volumes=` a mapping from mount path to volume, as a name or a `Volume`
handle:

```python
from chalkcompute import Sandbox, Volume

data = Volume("training-data")  # created if it doesn't exist
data.put_dir("./data")

sandbox = Sandbox(
    volumes={
        "/data": data,
        "/cache": "build-cache",  # by name; must already exist
    },
).run()
print(sandbox.exec("ls", "/data").stdout_text)
```

The list form works too, and is the only form that takes a `VolumeMount`:

```python
from chalkcompute import VolumeMount, VolumeMountType

sandbox = Sandbox(
    volumes=[
        ("build-cache", "/cache"),
        data,  # a handle on its own mounts at /volumes/<name>
        VolumeMount("scratch", "/scratch", type=VolumeMountType.EMPTY_DIR, size_limit="20Gi"),
    ],
).run()
```

Every compute surface accepts the same forms: `Sandbox`, `Container`,
`ScalingGroup`, `@function`, `@cls`, training functions, and `Image.build`.

To add volumes to a sandbox you configure step by step, call `mount_volume`
before `run()`. Without a path, the volume mounts at `/volumes/<name>`:

```python
sandbox = Sandbox(image="ubuntu:latest")
sandbox.mount_volume("build-cache", "/cache").mount_volume(data)  # /volumes/training-data
sandbox.run()
```

`mount_volume` on a running sandbox raises `SandboxError` rather than being
ignored.

## Pin a version or mount a fork

A handle keeps the version or fork it selects when you mount it:

| Mount | Sees | Writes |
|---|---|---|
| `Volume("v")` | the `main` ref | published to `main` |
| `Volume("v").fork("agent-1")` | its own ref, starting at the current version | published to that ref |
| `Volume("v").at_version(42)` | version 42, unchanged | staged locally, never committed |

Give each sandbox that writes to a shared volume its own fork, so writers don't
overwrite each other, and pin a version for reproducible reads.

By default a sandbox's pending writes are published after its processes exit
when it terminates. `sandbox.terminate(volume_commit_policy=VolumeCommitPolicy.ABANDON)`
discards them.

## Give a running sandbox new files

Since mounts can't change while a sandbox runs, either:

- copy the files in with [`sandbox.fs`](sandbox-filesystem.md) (`upload_file`,
  `upload_files`), or
- terminate the sandbox and create a new one with the volume. Files outside
  mounted volumes are lost, so keep work you need in a volume.

## How this compares to Modal, E2B, and Daytona

Surveyed 2026-12-08 from each vendor's public docs and SDK source.

| | Chalk | Modal | E2B (volumes in private beta) | Daytona (v2 SDK) |
|---|---|---|---|---|
| Mount at create | `volumes={path: vol}` or `[(vol, path)]` | `volumes={path: vol}` | `volume_mounts={path: vol_or_name}` | `volumes=[VolumeMount(volume_id, mount_path)]` |
| Mount into a running sandbox | No | No (only `mount_image`, for images) | No: mounts can't change on resume, connect, or fork | No |
| Default mount path | `/volumes/<name>` | None | None | None; system dirs refused |
| Read-only mount | Pin a version (writes are never committed) | `with_mount_options(read_only=True)` | No | Bucket volumes only |
| Subdirectory mount | No | `with_mount_options(sub_path=...)` | No | `subpath=` |
| Versions and forks | Immutable versions, named refs (forks) | None (v1/v2 is the storage format) | None documented | `manifest_id` per pull; no rollback |
| When writes are shared | Published at terminate (or abandoned) | Background commits plus `commit()`/`reload()` | Network FS; semantics undocumented | Background save; readers call `pull()` |
| Files without a sandbox | `put_file`, `put_dir`, `batch_upload`, `read_file`, `listdir` | `batch_upload`, `read_file`, `listdir` | `write_file`, `read_file`, `list` | None found |
| Get or create by name | `Volume(name)` creates if missing | `from_name(create_if_missing=True)` | No | `get(name, create=True)` |

Sources: [Modal Sandbox](https://modal.com/docs/reference/modal.Sandbox),
[Modal volumes](https://modal.com/docs/guide/volumes),
[E2B mount](https://docs.e2b.dev/volumes/mount),
[E2B beta limits](https://docs.e2b.dev/faq/volumes-beta-limitations),
[Daytona volumes](https://www.daytona.io/docs/en/volumes),
[Daytona v2 SDK](https://github.com/daytona/clients/blob/main/sdk-python/src/daytona/v2/types.py).

None of the three attaches a volume to a running sandbox; all of them take
mounts at create time keyed by path, which is the shape Chalk's mapping form
follows. Chalk is the only one with immutable versions and forks.

## Not yet supported

### Attaching a volume to a running sandbox

No platform RPC exists for it, so the SDK has no method for it. A possible API:

```proto
service SandboxService {
  // Mounts a volume into a running HOST sandbox. Fails if mount_path is in
  // use or the sandbox's compute class can't take new mounts.
  rpc AttachVolume(AttachVolumeRequest) returns (AttachVolumeResponse);
  // Unmounts it, publishing or abandoning pending writes.
  rpc DetachVolume(DetachVolumeRequest) returns (DetachVolumeResponse);
}

message AttachVolumeRequest {
  string sandbox_id = 1;
  VolumeMount mount = 2;  // versioned_chalkfs only
}

message AttachVolumeResponse {
  VolumeMount mount = 1;  // with the resolved version_id
}

message DetachVolumeRequest {
  string sandbox_id = 1;
  string mount_path = 2;
  VolumeCommitPolicy commit_policy = 3;
}

message DetachVolumeResponse {}
```

In the SDK this would be `sandbox.attach_volume(volume, mount_path=None)` and
`sandbox.detach_volume(mount_path)`. The SDK can't add this without that RPC:
the host agent has to add the ChalkFS mount to a sandbox that is already
running.

#### What the runtimes allow

Tested 2026-12-08 with `runsc` release-20260511.0 (the AMI's pinned version)
and `runc`, in a privileged container, using `bindfs` to stand in for
`chalkfs-fuse`. The tests used Chalk's runsc flags: systrap, a directory-backed
`--overlay2` root, no network, and `rbind,rw` volume binds.

**gVisor (`HOST` sandboxes): works under an attach root.** gVisor has no RPC
that adds a directory mount to a running container. Its only mount RPC,
`runsc debug --mount`, takes read-only EROFS images. A host mount does reach
the sandbox, though, if it is made under a directory that was bind-mounted in
at start:

1. At create, the hypervisor makes a per-sandbox attach directory a shared
   mount (`mount --bind d d; mount --make-rshared d`) and binds it into the
   sandbox, for instance at `/volumes`.
2. To attach, it starts `chalkfs-fuse` on a new subdirectory of the attach
   directory. The sandbox sees it at `/volumes/<name>` right away, for reads
   and writes, in both directions, with directfs on or off.
3. To detach, it lazily unmounts the subdirectory (`umount -l`). A plain
   unmount fails with EBUSY because the gofer holds file descriptors. The path
   empties in the sandbox and the FUSE daemon exits. Another volume can then
   be attached at the same path.
4. Snapshots keep working. `runsc checkpoint`, then re-mounting the volume
   under the attach directory, then `runsc restore` brought the sandbox back
   reading the volume, including files written after the checkpoint. That
   works because the volume is not in the OCI spec; only the attach root is.

Constraints:

- Volumes can attach only under the attach root, not at an arbitrary path.
- Mount-file access must stay `shared`, which is the default. With
  `--file-access-mounts=exclusive` the new mount never appeared.
- The spec must not ask for `shared` propagation, which runsc rejects.
  Propagation comes from the host side of the bind.
- Adding the attach root changes the sandbox spec. Snapshots taken without it
  won't restore with it, which is the same versioning problem the init mount
  already handles with a layout version.
- An attached volume should not show up in the sandbox's `/proc/mounts`
  (going by gVisor's source; not checked).
- With directfs, a stalled `chalkfs-fuse` can block sandbox threads. That is
  already true of volumes mounted at start.

There is a second way in, untested: `runsc exec --pass-fd` can hand in a FUSE
connection for an in-sandbox `mount -t fuse -o fd=N`. It needs a FUSE server
that speaks the raw protocol over a socket, and gVisor's FUSE has no mmap, so
binaries and shared libraries on the volume wouldn't load.

**Cloud Hypervisor (`VM` sandboxes): possible once volumes exist there at
all.** Today the VM runtime refuses `versioned_chalkfs` mounts at create. The
planned design runs `chalkfs-fuse` in the guest (`VolumePlacement::GuestFuse`),
and the workload runs under `runc` inside the guest. For `runc`, both
approaches worked:

- the same attach root with `rslave` propagation;
- attaching at any path, by cloning the mount with
  `open_tree(OPEN_TREE_CLONE)`, joining the container's mount namespace, and
  calling `move_mount`, which is how LXD hotplugs disks.

So the guest agent could attach a volume without any VMM hotplug. Still
unverified:

- whether the guest kernel has FUSE (its config lists erofs, ext4, overlay,
  virtio-blk and vsock);
- how a guest-side `chalkfs-fuse` reaches storage from a sandbox with
  networking off.

The alternative is to keep `chalkfs-fuse` on the host and hotplug a virtio-fs
device (`ch-remote add-fs`), or announce submounts of one shared virtio-fs
directory. That needs `--memory shared=on` and a `virtiofsd` per share, and
wasn't tested.

### Read-only and subdirectory mounts

`VolumeMount` in the sandbox and container protos has no `read_only` or
`sub_path` field. A pinned version is effectively read-only, since its writes
are never committed. Real read-only and subdirectory mounts need those proto
fields and host support first.
