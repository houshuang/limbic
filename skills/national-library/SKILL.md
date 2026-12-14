---
name: national-library
description: Access and search the Norwegian National Library's digital archive of millions of books, newspapers, images, maps, and other media. Use this skill when users need to research Norwegian history, literature, news archives, or access digitized materials from Norway's national collection.
---

# Norwegian National Library Research Skill

## Acquire a book: one command, one inventory

To read, cite or OCR a whole item, do not write a fetcher. Run

```sh
python3 <skill-directory>/scripts/nb_inventory.py ITEM --out DIR --alto [--images 1600] [--id gran-1899]
```

ITEM is an item id, a URN or an `nb.no/items/...` link. It saves the catalogue record and manifest and
writes `inventory.json`: one row per scan in manifest order, gaps included, with the printed label, canvas,
viewer link, image address and hashes. `--alto` adds NB's own OCR and `lines.jsonl` (ordered lines with
coordinates); `--images` adds page images. A refused or empty page keeps its row with `failure` and the
command exits 1. Reruns fetch only what is missing. The inventory is the input for Smart OCR's
`export_pages.py` and for `limbic.evidence`. Standard library only; works with `curl`-less sandboxes.

Three numbers that differ, and the script keeps apart: the scan (one-based manifest order), the viewer's
`?page=` (zero-based), and the printed page (the canvas label, often `-`). In Gran 1899 printed p. 262 is
scan 264 and `?page=263`. Never derive one from another.

NB's OCR finds passages; it does not settle readings. Check a quoted word, name or number against the image.

## Access from where the agent runs

- `EVERYWHERE`: any machine.
- `NORWAY`: needs a Norwegian address. Stian's Mac has one; the alif server (Hetzner, Germany) and hosted
  fetch tools such as WebFetch do not. Use `curl` or the script from the Mac. A 401/403 or an empty image
  from elsewhere is the location, not a missing book.
- Reader-only items (in the catalogue record `accessInfo.actions` lacks `download` and `text`): the pages
  show in the NB reader but the text is not served. The Wergeland project captured these as reader
  screenshots with a ledger of scan numbers, then ran its own OCR; keep such captures private and record
  the route in the inventory.
- `NB`: on the library's premises only. Record the item as wanted; do not try to work around it.

Record denied, missing and unsearched editions as rows with a reason. They are findings.

## Overview

This skill enables you to access the Norwegian National Library (Nasjonalbiblioteket) API, which provides access to millions of digitized items including books, newspapers, historical documents, images, maps, music, and audiovisual materials.

## When to Use This Skill

Activate this skill when users:
- Search for Norwegian books, authors, or literary works
- Research Norwegian historical newspapers or news archives
- Look for historical images, maps, or documents from Norway
- Need bibliographic information or citations for Norwegian materials
- Want to access digitized pages from Norwegian publications
- Research Norwegian cultural history, politics, or social topics

## Quick Reference for Common Searches

**IMPORTANT: When users specify a year or time period, ALWAYS use date filtering!**

```
Books by author from specific year (RECOMMENDED):
https://api.nb.no/catalog/v1/items?q=author_name year:1895&filter=mediatype:bøker

Books by author from specific year (alternative with creator field):
https://api.nb.no/catalog/v1/items?q=creator:"Author Name" year:1895&filter=mediatype:bøker

Books by author (any year):
https://api.nb.no/catalog/v1/items?q=creator:"Author Name"&filter=mediatype:bøker

Newspapers from specific date:
https://api.nb.no/catalog/v1/items?q=date:[19050517 TO 19050517]&filter=mediatype:aviser

Items from date range (decade, multiple years):
https://api.nb.no/catalog/v1/items?q=search term date:[19000101 TO 19091231]

Items from specific year:
https://api.nb.no/catalog/v1/items?q=search term year:1895
```

## API Base URL

All requests use: `https://api.nb.no/`

No authentication is required for public endpoints.

## Core Capabilities

### 1. Search the Library Catalog

**Endpoint:** `/catalog/v1/items`

Use WebFetch to search across the entire collection:

```
WebFetch: https://api.nb.no/catalog/v1/items?q=QUERY&size=20&page=0
```

**Common Parameters:**
- `q` (required): Search query text (supports field-specific searches and date filters - see below)
- `filter`: Media type filter (see Media Types below)
- `size`: Results per page (default 20, max 100)
- `page`: Page number (0-based)
- `searchType`: `FULL_TEXT_SEARCH` (default), `TEXT_SEARCH`, or `FIELD_RESTRICTED_SEARCH`
- `digitalAccessibleOnly`: `true` to only show digitized items

**Media Type Filters:**
Add to URL as `&filter=mediatype:TYPE` where TYPE is:
- `bøker` - Books
- `aviser` - Newspapers
- `bilder` - Images
- `tidsskrift` - Magazines
- `kart` - Maps
- `musikk` - Music
- `film` - Films
- `radio` - Radio
- `TV` - Television

**Example Search:**
```
Search for books about Ibsen:
https://api.nb.no/catalog/v1/items?q=ibsen&filter=mediatype:bøker&size=10
```

**Date and Year Filtering:**

The `q` parameter supports field-specific searches and date filtering using special syntax. This is CRITICAL for time-specific searches:

**Field-Specific Search Syntax:**
Use `fieldname:value` within the `q` parameter to search specific fields:
- `title:pan` - Search for "pan" only in title field
- `creator:"Henrik Ibsen"` - Search for creator/author (use quotes for phrases)
- `year:1895` - Filter by specific year
- `month:5` - Filter by month (numeric: 1-12)
- `day:17` - Filter by specific day

**Date Range Syntax:**
Use `date:[YYYYMMDD TO YYYYMMDD]` for date ranges:
- `date:[18950101 TO 18951231]` - All of 1895
- `date:[19400517 TO 19450517]` - May 17, 1940 to May 17, 1945
- `date:[20110101 TO 20110331]` - First quarter of 2011

**IMPORTANT: Range queries are ONLY supported for the `date` field, not for `year`, `month`, or `day`.**

**Combining Filters:**
Combine multiple filters in the `q` parameter separated by spaces:
- `q=ibsen year:1895` - Search for "ibsen" published in 1895
- `q=creator:"Henrik Ibsen" year:1895` - Works by Ibsen from 1895
- `q=norge date:[19000101 TO 19091231]` - "norge" from 1900-1909
- `q=constitution month:5 day:17` - "constitution" on May 17 (any year)

**Date Format:**
- Use `YYYYMMDD` format for `date` field (e.g., 18950101 for January 1, 1895)
- Use `YYYY` format for `year` field (e.g., 1895)
- Use numeric 1-12 for `month` field
- Use numeric 1-31 for `day` field

**Best Practice for Year-Specific Searches:**
When searching for items from a specific year:
1. **Start with `year:YYYY` alone** - this typically gives the best results:
   ```
   q=ibsen year:1895&filter=mediatype:bøker
   ```
2. If you need date ranges (multiple years, specific months, etc.), use `date:` field:
   ```
   q=ibsen date:[18900101 TO 18991231]&filter=mediatype:bøker
   ```
3. **Avoid combining `year:` and `date:` in the same query** - this may be too restrictive and return no results

**Complete Example URLs:**
```
Find books by Ibsen published in 1895:
https://api.nb.no/catalog/v1/items?q=ibsen year:1895&filter=mediatype:bøker&size=20

Find books by Ibsen using creator field (more specific):
https://api.nb.no/catalog/v1/items?q=creator:"Henrik Ibsen" year:1895&filter=mediatype:bøker&size=20

Find newspapers from May 17, 1905:
https://api.nb.no/catalog/v1/items?q=date:[19050517 TO 19050517]&filter=mediatype:aviser&size=20

Find images of Oslo from the 1880s (decade range):
https://api.nb.no/catalog/v1/items?q=oslo date:[18800101 TO 18891231]&filter=mediatype:bilder&size=20
```

**Response Structure:**
The API returns JSON with:
- `page`: Pagination info (totalElements, totalPages, number, size)
- `_embedded.items[]`: Array of results, each containing:
  - `id`: Item identifier (use for subsequent requests)
  - `metadata`: Title, creators, dates, identifiers, etc.
  - `accessInfo`: Digital availability and access restrictions
  - `_links`: URLs for thumbnails, metadata, and presentation

**Key Fields to Extract:**
- `id`: The item identifier
- `metadata.title`: Item title
- `metadata.creators`: Authors/creators
- `metadata.originInfo.issued`: Publication date
- `metadata.originInfo.publisher`: Publisher
- `metadata.mediaTypes`: Type of media
- `metadata.identifiers.urn`: URN identifier
- `metadata.pageCount`: Number of pages
- `accessInfo.isDigital`: Whether digitized
- `accessInfo.accessAllowedFrom`: `EVERYWHERE`, `NORWAY`, or `NB` (library only)
- `_links.thumbnail_medium.href`: Thumbnail image URL

### 2. Get Detailed Metadata

**Endpoints:**
- `/catalog/v1/metadata/{id}/mods` - MODS XML (most comprehensive)
- `/catalog/v1/metadata/{id}/dublincore` - Dublin Core format
- `/catalog/v1/metadata/{id}/marcxml` - MARC XML format

Use the `id` from search results. MODS format is recommended as it contains the most detailed information.

**Example:**
```
https://api.nb.no/catalog/v1/metadata/ITEM_ID/mods
```

### 3. Access Page Images

**Endpoint:** `/catalog/v1/iiif/{id}/manifest`

Get IIIF manifest to access page images:

```
https://api.nb.no/catalog/v1/iiif/ITEM_ID/manifest
```

The manifest contains:
- `sequences[0].canvases[]`: Array of pages
- Each canvas has image URLs in `images[0].resource["@id"]`

**Image Size Options:**
Modify the IIIF image URL to get different sizes:
- Thumbnail: Replace `/full/full/` with `/full/0,64/`
- Small: `/full/0,128/`
- Medium: `/full/0,200/`
- Large: `/full/0,400/`
- Full size: `/full/full/`

**Example:**
```
https://www.nb.no/services/image/resolver/URN:NBN:no-nb_digavis.../full/0,200/0/native.jpg
```

### 4. Get Page Structure

**Endpoint:** `/catalog/v1/metadata/{id}/struct`

Returns XML with detailed page-by-page structure, including:
- Page order and labels
- URN for each page
- Page types (cover, content, etc.)

### 5. Get Citations

**Endpoints:**
- `/catalog/v1/reference/{id}/enw` - EndNote format
- `/catalog/v1/reference/{id}/ris` - RIS format
- `/catalog/v1/reference/{id}/wiki` - Wikipedia citation format

## Workflow Examples

### Example 1: Search for Historical Newspapers

```
User: "Find newspaper articles about the 1905 Norwegian dissolution from Sweden"

Steps:
1. Search newspapers with relevant terms:
   https://api.nb.no/catalog/v1/items?q=1905+union&filter=mediatype:aviser&size=20

2. Present results with titles, dates, and access info

3. If user wants to see pages, get IIIF manifest for specific item:
   https://api.nb.no/catalog/v1/iiif/ITEM_ID/manifest

4. Extract and present image URLs for relevant pages
```

### Example 2: Research a Norwegian Author

```
User: "I'm researching Knut Hamsun's works"

Steps:
1. Search for books by Hamsun:
   https://api.nb.no/catalog/v1/items?q=creator:"Knut Hamsun"&filter=mediatype:bøker&size=20

2. Present list of works with publication dates

3. For detailed information on a specific work:
   https://api.nb.no/catalog/v1/metadata/ITEM_ID/mods

4. If user needs citation:
   https://api.nb.no/catalog/v1/reference/ITEM_ID/ris
```

### Example 2b: Find Books by Author from Specific Year

```
User: "Find books written by Ibsen in 1895"

Steps:
1. Search for books by Ibsen published in 1895 using year filter (RECOMMENDED):
   https://api.nb.no/catalog/v1/items?q=ibsen year:1895&filter=mediatype:bøker&size=20

2. Present results with:
   - Title (metadata.title)
   - Publication date (metadata.originInfo.issued)
   - Publisher (metadata.originInfo.publisher)
   - Item ID for further requests
   - Digital access info (accessInfo.accessAllowedFrom)
   - Distinguish between books BY Ibsen vs books ABOUT Ibsen using metadata.creators

3. If results are insufficient or you need to narrow down:
   - Use creator field for more precision: q=creator:"Henrik Ibsen" year:1895
   - For date ranges: q=ibsen date:[18940101 TO 18961231]
   - Check for variant name spellings or translations
```

### Example 3: Find Historical Images

```
User: "Show me historical images of Oslo from the 1800s"

Steps:
1. Search images with date context:
   https://api.nb.no/catalog/v1/items?q=oslo&filter=mediatype:bilder&size=20

2. Review results for dates in metadata.originInfo.issued

3. Extract thumbnail URLs from _links.thumbnail_medium.href

4. For higher resolution, get IIIF manifest and provide image URLs
```

## Important Guidelines

### Result Presentation

When presenting search results:
1. **Summarize key information** clearly:
   - Title and creators
   - Publication date and type
   - Digital availability
   - Access restrictions (if any)

2. **Include the item ID** so users can request more details

3. **Show pagination info** (e.g., "Showing 20 of 3,247 results")

4. **Offer to**:
   - Show more results (next page)
   - Get detailed metadata
   - Access page images (if digitized)
   - Generate citations

### Access Restrictions

Pay attention to `accessInfo.accessAllowedFrom`:
- `EVERYWHERE`: Fully accessible online
- `NORWAY`: Only accessible from Norwegian IP addresses
- `NB`: Only accessible at National Library premises

Inform users if content has access restrictions.

### Handling Large Result Sets

- Default to 20 results per page
- Inform users of total results
- Offer to search with more specific terms if results are too broad
- Use page parameter to navigate results

### Date Handling

**Input Dates (for queries):**
When constructing queries with date filters:
- `year:` field uses `YYYY` format (e.g., `year:1895`)
- `date:` field uses `YYYYMMDD` format (e.g., `date:[18950101 TO 18951231]`)
- `month:` field uses numeric 1-12 (e.g., `month:5`)
- `day:` field uses numeric 1-31 (e.g., `day:17`)

**Output Dates (in API responses):**
Dates in API responses (`metadata.originInfo.issued`) may be formatted as:
- `YYYYMMDD` (e.g., "20141002" = October 2, 2014)
- `YYYY` (year only)
- `YYYYMM` (year and month)
- Date ranges or approximate dates

Always parse and present these in human-readable format for the user.

### Language

- The API uses Norwegian for some fields (media types, etc.)
- Translate media type names when presenting results
- Results may be in Norwegian, Danish, Sami, or other languages
- Check `metadata.languages` for language information

### Working with URNs

Items are identified by URNs (Uniform Resource Names) like:
`URN:NBN:no-nb_digavis_aftenposten_null_null_20141002_57_147_1`

These are used for:
- Unique identification
- Image resolution via IIIF
- Permanent references

## Error Handling

If a request fails:
1. Check the item ID is correct
2. Verify the item exists and is accessible
3. Some items may not have digital content
4. Access may be restricted by geography
5. Provide clear error messages to the user

## Tips for Effective Searches

1. **Use proper date filtering** for time-specific searches:
   - Use `year:YYYY` for specific year (e.g., `year:1895`) - RECOMMENDED for single years
   - Use `date:[YYYYMMDD TO YYYYMMDD]` for date ranges (e.g., `date:[18900101 TO 18991231]`)
   - Do NOT combine `year:` and `date:` filters - use one or the other
   - NEVER search without date filters when the user specifies a year or time period

2. **Use field-specific searches** for precise results:
   - `creator:"Author Name"` - Search by author/creator
   - `title:"Book Title"` - Search in title field only
   - Use quotes for multi-word phrases

3. **Use Norwegian terms** when relevant (e.g., "Norge" instead of "Norway")

4. **Combine keywords and filters** for specific results:
   - `q=creator:"Henrik Ibsen" year:1895&filter=mediatype:bøker`

5. **Use media type filters** to narrow searches

6. **Try alternative spellings** (historical Norwegian orthography varied)

7. **Check digitalAccessibleOnly=true** if user needs immediate online access

## Citation Best Practices

When users need citations:
1. Retrieve RIS format for academic reference managers
2. Retrieve EndNote format for EndNote users
3. Retrieve Wikipedia format for informal citations
4. Include permanent URN identifiers in citations
5. Note access restrictions in citation notes

## Multi-Step Research

For comprehensive research tasks:
1. **Start broad**, then narrow based on results
2. **Show representative samples** before retrieving large amounts of data
3. **Confirm before fetching many images** (be mindful of bandwidth)
4. **Organize findings** by relevance, date, or type
5. **Cross-reference** between related items when appropriate

## Limitations

Be aware that:
- Not all items are digitized (check `accessInfo.isDigital`)
- OCR text quality varies, especially for older materials
- Some content requires geographic access (Norway-only)
- Very large items may have hundreds of pages
- Historical materials may use old spellings and language forms

## Summary

This skill enables comprehensive research using Norway's national digital archive. Always:
- Query the API with `curl` (or WebFetch where it exists and the item is open everywhere)
- Parse JSON responses carefully
- Present information clearly with context
- Respect access restrictions
- Offer appropriate next steps to users
- Handle pagination for large result sets

The Norwegian National Library API is a powerful tool for historical research, literary studies, genealogy, and exploring Norwegian cultural heritage.

## Evidence handoff for commentary and history

Keep a per-edition inventory for Smart OCR and Limbic evidence. Record stable work and edition IDs, source family, permanent URN, NB item URL, access conditions and expected scan count. For every scan, including covers and gaps, retain one-based sequence, IIIF canvas, printed label, exact viewer URL, image hash and available ALTO regions. Verify page offsets against labels and facsimiles. Avoid inferring printed numbers from the viewer parameter. Reuse prior captures and ALTO by edition and canvas. Track missing, denied and unsearched editions separately. Hand the ordered inventory to Smart OCR's export_pages.py and scholarly-commentary for comparison. Retain access restrictions on all derivatives.
