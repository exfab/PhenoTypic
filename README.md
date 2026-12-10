# PhenoTypic documentation archive

Documentation for PhenoTypic releases that are no longer on the live site
(https://exfab.github.io/PhenoTypic/, which shows the newest three releases and
`experimental`). GitHub Pages refuses sites over 10 GB, so older versions move
here; the docs workflow adds a version each time a new release pushes one out.

- `vX.Y.Z/` -- the built HTML of that release, exactly as it was on `gh-pages`.
- `legacy-root/` -- the unversioned build that sat at the site root before
  versioned docs existed.

Read one version without cloning the rest:

    git fetch origin docs-archive
    git archive FETCH_HEAD v0.17.3 | tar -x -C <dir>

then open `<dir>/v0.17.3/index.html`. Links to other versions and to the live
site's switcher point at exfab.github.io and will not resolve for these.
