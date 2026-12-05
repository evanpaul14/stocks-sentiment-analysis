-- sentiment_json was never used for sentiment: the SEO page cache repurposed it to
-- hold the weekly index snapshot (price, day/week change) for the ^DJI/^IXIC/^GSPC
-- recap pages. Name it for what it holds. Rows for single stocks only ever held
-- legacy Flask-era data here (unread), so clear those.
ALTER TABLE sentiment_page_cache RENAME COLUMN sentiment_json TO index_weekly_json;

UPDATE sentiment_page_cache SET index_weekly_json = NULL WHERE ticker NOT LIKE '^%';
