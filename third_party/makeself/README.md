# Makeself 2.7.1: third-party notice and local modification

Makeself is an upstream project maintained at https://github.com/megastep/makeself.
The RUHMI self-extracting installers are documented as generated with Makeself 2.7.1.
Makeself is licensed under the GNU General Public License, version 2 (GPL-2.0).
See [COPYING](COPYING) for the license text.

## Local change

The supplied patch adds the archive-generation option `--less-pager` to select
`less -e -X` for displaying the license text, with blank lines around it.
An explicitly set `PAGER` takes precedence. The patch also changes handling
of unavailable pagers and end-of-file while reading the acceptance response.
The modified files are `makeself.sh`, `makeself-header.sh`, and `makeself.1`.

- Patch: [0001-feat-add-alternative-pager-less-for-document-scrolli.patch](0001-feat-add-alternative-pager-less-for-document-scrolli.patch)
- Upstream contribution: https://github.com/megastep/makeself/pull/364
- Upstream release: Makeself 2.7.1 (`release-2.7.1`).
- Reported source commit: `370ee01` (provided for this release; verify whether this identifies the upstream baseline or the locally patched checkout before treating it as a reproducible source reference).
- Patch commit recorded in the supplied mail-format patch: `165fe2e19d8470d5eacd59177464aa408a21dc41`.
- Original source: https://github.com/megastep/makeself

The patch is retained locally regardless of the upstream pull-request status.
Do not assume upstream has accepted or merged the change.

## Source availability and redistribution

This folder provides the GPL-2.0 license and the local source changes, not a
complete standalone Makeself source distribution. For a redistributable source
package, retain the matching upstream source revision together with this patch,
or provide the complete corresponding modified Makeself source. Ensure the
actual source used to build each distributed installer is identifiable and
available under the applicable GPL-2.0 terms. Preserve upstream copyright
notices and prominent modification notices.

The GPL-2.0 obligations for Makeself do not automatically change the license
of independent RUHMI payload files merely because Makeself packages them.
However, a self-extracting installer contains a Makeself executable shell
header, so that header is not merely passive data. Other bundled software and
models retain their own applicable licenses and notices.

## Reproduction and checks

Apply the supplied patch to the matching Makeself source checkout using
`git apply --check` followed by `git apply`, or use `git am` for the original
mail-format patch. Do not apply both methods. The `--less-pager` option is a
Makeself *archive creation* option, not an option for running an installer.

Before release, confirm which Makeself revision and options produced each
installer, and test the license display, explicit `PAGER` override, missing
`less` fallback, rejection/EOF, checksum verification, and installation.
This documentation does not assert that those runtime tests were performed.
