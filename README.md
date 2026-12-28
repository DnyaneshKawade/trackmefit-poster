# trackmefit-poster

Runs the timed Instagram and Facebook posts for Track Me Fit.

This repo holds only one file: `.github/workflows/social.yml`. Each run reads the app's code with a read-only key and runs its poster. It posts only while the app repo is private, so the two never both post.

Keys live in this repo's Actions secrets: `APP_REPO_TOKEN`, `META_PAGE_TOKEN`, `SUPABASE_SERVICE_KEY` and `SUPABASE_URL`. Run logs show captions and post ids, never code or keys.
