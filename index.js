#!/usr/bin/env node
"use strict";

const puppeteer = require("puppeteer");
const fs = require("fs");
const path = require("path");

// Simple base64 helper
const base64 = {
    decode(value) {
        if (typeof value !== "string" || value.length === 0) return "";
        try {
            return Buffer.from(value, "base64").toString("utf8");
        } catch (_) {
            return value;
        }
    },
};

// Load .env values into process.env (uses dotenv if available, falls back to simple parser)
(function loadEnv() {
    try {
        require("dotenv").config();
        return;
    } catch (_err) {
        // Fallback: simple .env parser
        try {
            const envPath = path.resolve(process.cwd(), ".env");
            const content = fs.readFileSync(envPath, "utf8");
            content.split(/\r?\n/).forEach((line) => {
                if (!line || line.trim().startsWith("#")) return;
                const idx = line.indexOf("=");
                if (idx === -1) return;
                const key = line.slice(0, idx).trim();
                const val = line.slice(idx + 1).trim().replace(/^['"]|['"]$/g, "");
                if (!(key in process.env)) process.env[key] = val;
            });
        } catch (_) {
            // no-op if .env not present
        }
    }
})();

// -------------------------
// OCR utilities (on-demand)
// -------------------------
async function ensureDeps() {
    try {
        return {
            sharp: require("sharp"),
            Tesseract: require("tesseract.js"),
        };
    } catch (err) {
        console.error(
            "Missing dependencies for OCR. Please install them:\n  npm i sharp tesseract.js"
        );
        throw err;
    }
}

async function preprocessImage(sharp, inputPathOrBuffer) {
    const image = sharp(inputPathOrBuffer, { failOn: false }).rotate(); // honor EXIF rotation
    const meta = await image.metadata();
    const minWidth = 1000; // upscale small images to improve OCR and avoid tesseract scale errors
    let pipeline = image;
    if (meta && typeof meta.width === "number" && meta.width > 0 && meta.width < minWidth) {
        const targetWidth = Math.max(minWidth, meta.width);
        pipeline = pipeline.resize({ width: targetWidth });
    }
    return await pipeline
        .grayscale()
        .normalize()
        .sharpen()
        .toFormat("png")
        .toBuffer();
}

function parseLatestDate(text) {
    const matches = [];
    // Allow 1-2 digit day/hour and optional seconds; allow 2 or 4-digit year
    const re = /(\d{1,2}[\/-]\d{1,2}[\/-](\d{2}|\d{4}))\s+(\d{1,2}:\d{2}(?::\d{2})?)/g;
    let m;
    while ((m = re.exec(text)) !== null) {
        const [_, d, yearPart, t] = m;
        const [dd, mm, y] = d.split(/[\/-]/);
        const yyyy = yearPart.length === 2 ? 2000 + parseInt(yearPart, 10) : parseInt(yearPart, 10);
        const [HH, MM, SS = "00"] = t.split(":");
        const date = new Date(parseInt(yyyy, 10), parseInt(mm, 10) - 1, parseInt(dd, 10), parseInt(HH, 10), parseInt(MM, 10), parseInt(SS, 10));
        if (!isNaN(date.getTime())) matches.push({ raw: `${d} ${t}`, date });
    }
    if (matches.length === 0) return null;
    matches.sort((a, b) => b.date - a.date);
    return matches[0];
}

function parseAmountIDR(text) {
    // Normalize spacing and case
    const norm = text.replace(/\u00A0/g, " ").replace(/[|]/g, "I");

    // Prefer a line containing Total/Nilai and Rp close by
    const preferRe = /(nilai\s*total|total)[^\n]*?rp\s*([0-9]{1,3}(?:[.,][0-9]{3}){1,3}|[0-9]{3,6})/i;
    const prefer = preferRe.exec(norm);
    if (prefer && prefer[2]) {
        return normalizeCurrency(prefer[2]);
    }

    // Fallback: any Rp amount
    const anyRe = /rp\s*([0-9]{1,3}(?:[.,][0-9]{3}){1,3}|[0-9]{3,6})/gi;
    let m;
    let best = null;
    while ((m = anyRe.exec(norm)) !== null) {
        const parsed = normalizeCurrency(m[1]);
        if (!parsed) continue;
        // Heuristic: ignore unrealistic small (< 500) or too big (> 5,000,000)
        if (parsed.value < 500 || parsed.value > 5000000) continue;
        if (!best || parsed.value > best.value) best = parsed;
    }
    return best;
}

function normalizeCurrency(raw) {
    const cleaned = (raw || "").replace(/[^0-9.,]/g, "");
    // Convert both "10,000" and "10.000" to plain number
    const num = parseInt(cleaned.replace(/[.,]/g, ""), 10);
    if (isNaN(num)) return null;
    return { raw, value: num };
}

async function ocrImages(imagePaths) {
    const { sharp, Tesseract } = await ensureDeps();
    // Initialize a worker for better accuracy and control
    const worker = await Tesseract.createWorker();
    const lang = "eng+ind"; // English + Indonesian
    await worker.loadLanguage(lang);
    await worker.initialize(lang);
    await worker.setParameters({
        tessedit_pageseg_mode: "6", // Assume a block of text
        tessedit_char_whitelist: "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz :./-,Rp",
    });
    const results = [];
    for (const p of imagePaths) {
        const abs = path.resolve(process.cwd(), p);
        try {
            if (!fs.existsSync(abs)) {
                console.warn(`File not found: ${abs}`);
                continue;
            }
            const pre = await preprocessImage(sharp, abs);
            let { data } = await worker.recognize(pre);
            let text = data && data.text ? data.text : "";
            const latest = parseLatestDate(text);
            const amount = parseAmountIDR(text);
            // If both failed, try a sparse-text pass
            if (!latest && !amount) {
                await worker.setParameters({ tessedit_pageseg_mode: "11" });
                const retry = await worker.recognize(pre);
                text = retry && retry.data && retry.data.text ? retry.data.text : text;
            }
            const latest2 = latest || parseLatestDate(text);
            const amount2 = amount || parseAmountIDR(text);
            results.push({
                file: abs,
                text,
                latestDate: latest2 ? latest2.raw : null,
                amountIDR: amount2 ? amount2.value : null,
                amountRaw: amount2 ? amount2.raw : null,
            });
        } catch (err) {
            console.error(`OCR failed for ${abs}:`, err && err.message ? err.message : err);
            results.push({ file: abs, error: String(err && err.message ? err.message : err) });
        }
    }
    await worker.terminate();
    return results;
}

// -------------------------
// Filename parsing utilities
// -------------------------
function parseFromFilename(filePath) {
    const base = path.basename(filePath, path.extname(filePath));
    // Pattern: dd-mm-yyyy amount OR dd-mm-yy amount
    const m = /^(\d{1,2}-\d{1,2}-(\d{2}|\d{4}))\s+(\d{3,7})$/.exec(base);
    if (!m) return null;
    const dateStr = m[1];
    const yearPart = m[2];
    const amountStr = m[3];
    const yyyy = yearPart.length === 2 ? 2000 + parseInt(yearPart, 10) : parseInt(yearPart, 10);
    const [dd, mm] = dateStr.split("-").slice(0, 2).map((x) => parseInt(x, 10));
    const date = `${String(dd).padStart(2, "0")}-${String(mm).padStart(2, "0")}-${String(yyyy)}`;
    const amount = parseInt(amountStr, 10);
    if (!amount || isNaN(amount)) return null;
    return { date, amount };
}

// Click a visible button whose exact text matches one of the provided labels
async function clickFirstMatchingButton(page, labels) {
    for (const label of labels) {
        const xpath = `//button[normalize-space()='${label}']`;
        const handles = await page.$x(xpath);
        if (handles && handles.length) {
            await handles[0].click();
            return label;
        }
    }
    // Fallback: common primary footer button
    const primary = await page.$('button.btn-footer.btn-primary');
    if (primary) {
        await primary.click();
        return 'btn-footer.btn-primary';
    }
    return null;
}

// Set input value reliably and dispatch events
async function setInputValue(page, selector, value) {
    const el = await page.waitForSelector(selector, { visible: true, timeout: 20000 });
    await el.focus();
    await page.evaluate((s) => {
        const input = document.querySelector(s);
        if (!input) return;
        input.value = '';
        input.dispatchEvent(new Event('input', { bubbles: true }));
    }, selector);
    await page.type(selector, String(value), { delay: 10 });
    await page.evaluate((s) => {
        const input = document.querySelector(s);
        if (!input) return;
        input.dispatchEvent(new Event('change', { bubbles: true }));
        input.dispatchEvent(new Event('blur', { bubbles: true }));
    }, selector);
}

// Fill bsdatepicker input with multiple formats and keystrokes
async function fillDateField(page, selector, ddmmyyyy) {
    const el = await page.waitForSelector(selector, { visible: true, timeout: 20000 });
    await el.focus();
    // Clear thoroughly
    await page.keyboard.down(process.platform === 'darwin' ? 'Meta' : 'Control');
    await page.keyboard.press('KeyA');
    await page.keyboard.up(process.platform === 'darwin' ? 'Meta' : 'Control');
    await page.keyboard.press('Backspace');
    // Try dd-mm-yyyy
    await page.type(selector, ddmmyyyy, { delay: 10 });
    await page.keyboard.press('Tab');
    const v1 = await page.$eval(selector, (i) => i.value);
    if (v1 && v1.trim()) return true;
    // Try dd/mm/yyyy
    const alt = ddmmyyyy.replace(/-/g, '/');
    await el.focus();
    await page.keyboard.down(process.platform === 'darwin' ? 'Meta' : 'Control');
    await page.keyboard.press('KeyA');
    await page.keyboard.up(process.platform === 'darwin' ? 'Meta' : 'Control');
    await page.keyboard.press('Backspace');
    await page.type(selector, alt, { delay: 10 });
    await page.keyboard.press('Tab');
    const v2 = await page.$eval(selector, (i) => i.value);
    return !!(v2 && v2.trim());
}

function normalizeNumberString(value) {
    if (!value) return 0;
    const cleaned = String(value).replace(/[^0-9]/g, "");
    return cleaned ? parseInt(cleaned, 10) : 0;
}

// Fill currency: just raw digits, no formatting
async function fillCurrencyAmount(page, selector, amountInteger) {
    const el = await page.waitForSelector(selector, { visible: true, timeout: 20000 });
    await el.focus();
    await page.keyboard.down(process.platform === 'darwin' ? 'Meta' : 'Control');
    await page.keyboard.press('KeyA');
    await page.keyboard.up(process.platform === 'darwin' ? 'Meta' : 'Control');
    await page.keyboard.press('Backspace');
    await page.type(selector, String(amountInteger), { delay: 10 });
    return true;
}

// Open a specific ng-select by its placeholder text and choose an option by label
async function openNgSelectAndChoose(page, placeholderText, optionLabel) {
    // Open specific ng-select by its placeholder text
    const container = await page.evaluateHandle((placeholder) => {
        const all = Array.from(document.querySelectorAll('.ng-select .ng-select-container'));
        return all.find((c) => {
            const ph = c.querySelector('.ng-placeholder');
            return ph && ph.textContent && ph.textContent.trim() === placeholder;
        }) || null;
    }, placeholderText);
    if (!container) return false;
    await container.asElement().click();
    await page.waitForSelector('ng-dropdown-panel .ng-option', { visible: true, timeout: 10000 });
    const clicked = await page.$$eval('ng-dropdown-panel .ng-option .ng-option-label', (els, label) => {
        const el = els.find((e) => e.textContent && e.textContent.trim().toLowerCase() === String(label).toLowerCase());
        if (el) {
            (el.closest('.ng-option') || el).dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
            (el.closest('.ng-option') || el).click();
            return true;
        }
        return false;
    }, optionLabel);
    return !!clicked;
}

// Open a specific ng-select by field id and choose an option by label
async function selectNgById(page, fieldId, optionLabel) {
    const containerSelector = `#${fieldId} .ng-select-container`;
    await page.waitForSelector(containerSelector, { visible: true, timeout: 20000 });
    await page.click(containerSelector);
    await page.waitForSelector('ng-dropdown-panel .ng-option', { visible: true, timeout: 10000 });
    const clicked = await page.$$eval('ng-dropdown-panel .ng-option .ng-option-label', (els, label) => {
        const el = els.find((e) => e.textContent && e.textContent.trim().toLowerCase() === String(label).toLowerCase());
        if (el) {
            (el.closest('.ng-option') || el).dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
            (el.closest('.ng-option') || el).click();
            return true;
        }
        return false;
    }, optionLabel);
    return !!clicked;
}

// Select a date in ngx-bootstrap bs-datepicker by navigating month/year and clicking the day
async function selectDateInBsDatepicker(page, containerSelector, ddmmyyyy) {
    const [dd, mm, yyyy] = ddmmyyyy.split('-').map((x) => parseInt(x, 10));
    const monthNames = ['Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli', 'Agustus', 'September', 'Oktober', 'November', 'Desember'];
    const inputSel = `${containerSelector} input`;
    const iconSel = `${containerSelector} .datepicker__icon-calendar`;

    function parseDisplayed(val) {
        if (!val) return null;
        console.log('val', val);
        const parts = String(val).trim().split(/\s+/); // e.g., "17 Okt 2025" or "17 Oktober 2025"
        if (parts.length < 3) return null;
        const d = parseInt(parts[0], 10);
        const monthToken = parts[1].toLowerCase();
        const fullIdx = monthNames.findIndex(n => n.toLowerCase() === monthToken);
        const abbrMap = {
            jan: 1, feb: 2, mar: 3, apr: 4, mei: 5,
            jun: 6, jul: 7, agu: 8, agt: 8, ags: 8,
            sep: 9, okt: 10, nov: 11, des: 12,
        };
        const abbrIdx = abbrMap[monthToken] || 0;
        const m = fullIdx >= 0 ? fullIdx + 1 : abbrIdx;
        const y = parseInt(parts[2], 10);
        if (!d || !m || !y) return null;
        return { d, m, y };
    }

    async function openPicker() {
        await page.waitForSelector(containerSelector, { visible: true, timeout: 10000 });
        const containerEl = await page.$(containerSelector);
        if (containerEl) {
            try { await containerEl.evaluate((el) => el.scrollIntoView({ block: 'center' })); } catch (_) { }
        }
        for (let i = 0; i < 3; i++) {
            try {
                if (await page.$(iconSel)) {
                    await page.click(iconSel);
                } else {
                    await page.click(inputSel);
                }
                await page.waitForSelector('bs-datepicker-container .bs-datepicker-head', { visible: true, timeout: 3000 });
                return true;
            } catch (_) {
                try { await page.keyboard.press('Escape'); } catch (_) { }
                await sleep(200);
            }
        }
        return false;
    }

    const openedOk = await openPicker();
    if (!openedOk) return false;
    for (let i = 0; i < 24; i++) {
        // Click the day number (non-other-month)
        const clicked = await page.$$eval('bs-datepicker-container table.days td span:not(.is-other-month)', (spans, day) => {
            const el = spans.find(s => s.textContent && s.textContent.trim() === String(day));
            if (el) { (el).dispatchEvent(new MouseEvent('mousedown', { bubbles: true })); (el).click(); return true; }
            return false;
        }, dd);
        if (!clicked) return false;

        // Verify input reflects target month/year
        await page.waitForSelector(inputSel, { visible: true, timeout: 5000 });
        const value = await page.$eval(inputSel, (i) => i.value);
        const disp = parseDisplayed(value);
        if (disp && disp.d === dd && disp.m === mm && disp.y === yyyy) return true;

        // Not the right month/year; reopen and navigate next/prev based on diff
        const reOpened = await openPicker();
        if (!reOpened) return false;
        if (disp) {
            const curIdx = disp.y * 12 + disp.m;
            const tgtIdx = yyyy * 12 + mm;
            if (curIdx < tgtIdx) {
                await page.click('bs-datepicker-container .bs-datepicker-head button.next');
            } else {
                await page.click('bs-datepicker-container .bs-datepicker-head button.previous');
            }
        } else {
            await page.click('bs-datepicker-container .bs-datepicker-head button.previous');
        }
    }
    return false;
}

// Try to select an option with exact text from any ng-select on the page
async function selectNgOptionAnywhere(page, text) {
    const containers = await page.$$('.ng-select .ng-select-container');
    for (const c of containers) {
        try {
            await c.click();
            await page.waitForSelector('ng-dropdown-panel .ng-option', { visible: true, timeout: 5000 });
            const xp = `//ng-dropdown-panel//span[contains(@class,'ng-option-label') and normalize-space()='${text}']`;
            const [opt] = await page.$x(xp);
            if (opt) {
                await opt.click();
                return true;
            }
            await page.keyboard.press('Escape');
        } catch (_) {
            // ignore and try next
        }
    }
    return false;
}

async function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// Idempotency store for submitted images (newline-delimited list of file names)
const IDEMPOTENCY_FILE = path.resolve(process.cwd(), '.submitted-images.txt');
function loadSubmittedMap() {
    try {
        const raw = fs.readFileSync(IDEMPOTENCY_FILE, 'utf8');
        const names = raw.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
        const stems = names.map((n) => getStem(n));
        return new Set(stems);
    } catch (_) {
        return new Set();
    }
}
// Async variant that also fetches from API and reconciles when possible
async function loadSubmittedMapWithFetch(page, imagesFiles, daysWindow = 30) {
    const localSet = loadSubmittedMap();
    try {
        // Attempt to reconcile with server (produces remote set and writes file)
        const remoteSet = await reconcileSubmittedList(page, imagesFiles, daysWindow);
        // Combine local + remote (union), then persist
        const combined = new Set([...remoteSet, ...localSet]);
        saveSubmittedMap(combined);
        return combined;
    } catch (err) {
        console.error('Error loading submitted map with fetch:', err);
        // Fallback to local-only
        return localSet;
    }
}
function saveSubmittedMap(keysSet) {
    try {
        const content = Array.from(keysSet).join('\n') + '\n';
        fs.writeFileSync(IDEMPOTENCY_FILE, content, 'utf8');
    } catch (_) { }
}
function makeImageKey(absPath) {
    return path.basename(absPath).split('.').slice(0, -1).join('.');
}

// Generic retry helper
async function withRetry(actionName, fn, attempts = 3, backoffMs = 800) {
    let lastErr;
    for (let i = 1; i <= attempts; i++) {
        try {
            return await fn();
        } catch (err) {
            lastErr = err;
            console.warn(`${actionName} failed (attempt ${i}/${attempts}):`, err && err.message ? err.message : err);
            if (i < attempts) await sleep(backoffMs * i);
        }
    }
    throw lastErr;
}

// Ensure an ng-select panel opens for a given container selector
async function ensureNgPanelOpen(page, containerSelector) {
    try {
        await page.click(containerSelector);
    } catch (_) { }
    try {
        await page.waitForSelector('ng-dropdown-panel .ng-option', { timeout: 3000 });
        return true;
    } catch (_) { }
    try {
        const arrow = await page.$(`${containerSelector} .ng-arrow-wrapper`);
        if (arrow) await arrow.click();
    } catch (_) { }
    try {
        await page.waitForSelector('ng-dropdown-panel .ng-option', { timeout: 3000 });
        return true;
    } catch (_) { }
    try {
        await page.keyboard.press('ArrowDown');
        await page.waitForSelector('ng-dropdown-panel .ng-option', { timeout: 3000 });
        return true;
    } catch (_) { }
    return false;
}

async function selectParkingClaim(page) {
    const containerSel = '#reimbursement-entry-form-item .ng-select-container';
    await page.waitForSelector(containerSel, { visible: true, timeout: 60000 });
    const opened = await ensureNgPanelOpen(page, containerSel);
    if (!opened) throw new Error('Failed to open Item dropdown');
    const clicked = await page.$$eval('ng-dropdown-panel .ng-option .ng-option-label', (els) => {
        const el = els.find(e => e.textContent && e.textContent.trim().toLowerCase() === 'parking claim');
        if (el) { (el.closest('.ng-option') || el).click(); return true; }
        return false;
    });
    if (!clicked) throw new Error('Parking Claim option not found');
}

// Build Cookie header from current browser session for api-apps.catapa.com
async function buildApiCookieHeader(page) {
    const cookies = await page.cookies('https://api-apps.catapa.com');
    if (!cookies || cookies.length === 0) return '';
    return cookies.map(c => `${c.name}=${c.value}`).join('; ');
}

// Fetch claims from Catapa API within a date window
async function fetchClaimsFromApi(page, startIso, endIso) {
    const https = require('https');
    const query = ``;
    const urlPath = `/benefitmanagement/employees/me/reimbursement-claims?query=${encodeURIComponent(query)}&sort=%2CASC&page=0&size=50`;
    const options = {
        hostname: 'api-apps.catapa.com',
        port: 443,
        path: urlPath,
        method: 'GET',
        headers: {
            'accept': 'application/json, text/plain, */*',
            'accept-language': 'in-ID',
            'origin': 'https://ess.catapa.com',
            'referer': 'https://ess.catapa.com/',
            'tenant': 'tiketdotcom',
            'user-agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X) AppleWebKit/537.36 (KHTML, like Gecko) Puppeteer Script',
        },
    };
    const cookieHeader = await buildApiCookieHeader(page);
    if (cookieHeader) options.headers['cookie'] = cookieHeader;
    

    return await new Promise((resolve, reject) => {
        const req = https.request(options, (res) => {
            let data = '';
            res.on('data', (chunk) => { 
                data += chunk;
                ; });
            res.on('end', () => {
                try {
                    const json = JSON.parse(data);
                    resolve(json && json.content ? json.content : []);
                } catch (e) {
                    reject(new Error(`API parse error: ${e.message}`));
                }
            });
        });
        req.on('error', (e) => reject(e));
        req.end();
    });
}

function toIsoFromDdMmYyyy(ddmmyyyy) {
    const [dd, mm, yyyy] = ddmmyyyy.split('-').map((x) => parseInt(x, 10));
    const mm2 = String(mm).padStart(2, '0');
    const dd2 = String(dd).padStart(2, '0');
    return `${yyyy}-${mm2}-${dd2}`;
}

async function verifySubmittedClaims(page, submittedNamesSet, windowStartIso, windowEndIso) {
    try {
        const claims = await fetchClaimsFromApi(page, windowStartIso, windowEndIso);
        const nameToReceipt = new Map();
        for (const c of claims) {
            const files = (c.reimbursementFiles || []);
            for (const f of files) {
                if (f && f.originalFilename) {
                    nameToReceipt.set(f.originalFilename, c.receiptDate);
                }
            }
        }
        for (const name of submittedNamesSet) {
            const apiReceipt = nameToReceipt.get(name);
            if (!apiReceipt) {
                console.warn(`[VERIFY] ${name} -> not found in API window ${windowStartIso}..${windowEndIso}`);
                continue;
            }
            // Parse expected date from filename
            const parsed = parseFromFilename(name);
            const expectedIso = parsed ? toIsoFromDdMmYyyy(parsed.date) : null;
            if (!expectedIso) {
                console.warn(`[VERIFY] ${name} -> cannot parse expected date from filename`);
                continue;
            }
            if (apiReceipt === expectedIso) {
                console.log(`[VERIFY] OK ${name} -> receiptDate=${apiReceipt}`);
            } else {
                console.warn(`[VERIFY] MISMATCH ${name} -> api=${apiReceipt} expected=${expectedIso}`);
            }
        }
    } catch (e) {
        console.warn('Verification failed:', e && e.message ? e.message : e);
    }
}

function getStem(name) {
    const idx = String(name).lastIndexOf('.');
    return idx > 0 ? name.slice(0, idx) : String(name);
}

async function fetchApiFilenameMap(page, startIso, endIso) {
    try {
        const claims = await fetchClaimsFromApi(page, startIso, endIso);
        const stems = new Set();
        for (const c of claims) {
            if (c.reimbursementItem.code !== 'PARKINGCLAIM') {
                continue;
            }
            if (c.approvalStatus === 'REJECTED') {
                console.log('REJECTED', 'f.originalFilename', c.reimbursementFiles[0].originalFilename);
                console.log('REJECTED_REASON', c.rejectionReason);
                continue;
            }
            for (const f of (c.reimbursementFiles || [])) {
                if (f && f.originalFilename) {
                    console.log('f.originalFilename', f.originalFilename);
                    stems.add(getStem(f.originalFilename));
                }
            }
        }
        return stems;
    } catch (error) {
        console.error('Error fetching API filename map:', error);
    }
}

async function reconcileSubmittedList(page, imagesFiles, daysWindow = 30) {
    // Derive window from images if possible, else fallback to N days
    const dates = [];
    for (const f of imagesFiles) {
        const parsed = parseFromFilename(path.basename(f));
        if (parsed && parsed.date) dates.push(parsed.date);
    }
    const today = new Date();
    let startIso;
    let endIso;
    if (dates.length) {
        const toDate = (ddmmyyyy) => {
            const [dd, mm, yyyy] = ddmmyyyy.split('-').map((x) => parseInt(x, 10));
            return new Date(yyyy, mm - 1, dd);
        };
        let minD = toDate(dates[0]);
        let maxD = toDate(dates[0]);
        for (const d of dates.slice(1)) {
            const dt = toDate(d);
            if (dt < minD) minD = dt;
            if (dt > maxD) maxD = dt;
        }
        const pad = (n) => String(n).padStart(2, '0');
        const start = new Date(minD.getTime() - 24 * 60 * 60 * 1000);
        const end = new Date(maxD.getTime() + 24 * 60 * 60 * 1000);
        startIso = `${start.getFullYear()}-${pad(start.getMonth() + 1)}-${pad(start.getDate())}`;
        endIso = `${end.getFullYear()}-${pad(end.getMonth() + 1)}-${pad(end.getDate())}`;
    } else {
        const pad = (n) => String(n).padStart(2, '0');
        const start = new Date(today.getTime() - daysWindow * 24 * 60 * 60 * 1000);
        startIso = `${start.getFullYear()}-${pad(start.getMonth() + 1)}-${pad(start.getDate())}`;
        endIso = `${today.getFullYear()}-${pad(today.getMonth() + 1)}-${pad(today.getDate())}`;
    }

    const remoteStems = await fetchApiFilenameMap(page, startIso, endIso);
    // If API yields nothing (e.g., auth/window issues), keep existing list
    if (!remoteStems || remoteStems.size === 0) {
        return loadSubmittedMap();
    }
    // Replace local .submitted-images.txt with remote stems
    const newSet = new Set(remoteStems);
    saveSubmittedMap(newSet);
    return newSet;
}

async function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

function gatherImageFilesFromArgs(args) {
    const start = args.indexOf("--ocr");
    if (start === -1) return null;
    const items = args.slice(start + 1);
    const exts = new Set([".png", ".jpg", ".jpeg", ".webp"]);
    const files = [];
    for (const item of items) {
        const target = path.resolve(process.cwd(), item);
        if (fs.existsSync(target) && fs.statSync(target).isDirectory()) {
            const dirFiles = fs
                .readdirSync(target)
                .filter((f) => exts.has(path.extname(f).toLowerCase()))
                .map((f) => path.join(target, f));
            files.push(...dirFiles);
        } else if (fs.existsSync(target) && exts.has(path.extname(target).toLowerCase())) {
            files.push(target);
        }
    }
    return files;
}

async function runOcrCliIfRequested() {
    const imageFiles = gatherImageFilesFromArgs(process.argv);
    if (!imageFiles) return false;
    if (!imageFiles.length) {
        console.error("No images provided. Usage: node index.js --ocr <img-or-dir> [more...]");
        process.exit(2);
    }
    // OCR disabled for now: parse from filenames instead
    for (const f of imageFiles) {
        const parsed = parseFromFilename(f);
        const payload = parsed
            ? { file: path.resolve(process.cwd(), f), latestDate: parsed.date, amountIDR: parsed.amount }
            : { file: path.resolve(process.cwd(), f), latestDate: null, amountIDR: null };
        console.log(JSON.stringify(payload));
    }
    return true;
}

// Graceful shutdown: close browser on interrupts and fatal errors
let browser;
let isShuttingDown = false;
async function gracefulExit(exitCode) {
    if (isShuttingDown) return;
    isShuttingDown = true;
    try {
        if (browser) {
            await browser.close();
        }
    } catch (err) {
        console.error("Error during browser close:", err);
    } finally {
        process.exit(typeof exitCode === "number" ? exitCode : 0);
    }
}

process.on("SIGINT", () => {
    console.log("\nReceived SIGINT. Closing browser...");
    gracefulExit(0);
});
process.on("SIGTERM", () => {
    console.log("Received SIGTERM. Closing browser...");
    gracefulExit(0);
});
process.on("unhandledRejection", (reason) => {
    console.error("Unhandled promise rejection:", reason);
    gracefulExit(1);
});
process.on("uncaughtException", (err) => {
    console.error("Uncaught exception:", err);
    gracefulExit(1);
});

(async () => {
    // If OCR mode requested, run it and exit
    if (await runOcrCliIfRequested()) return;

    const targetUrl = "https://ess.catapa.com/dashboard/menu/reimbursement/request/add";

    browser = await puppeteer.launch({
        headless: false, // headful mode
        defaultViewport: null,
        args: ["--start-maximized"],
    });

    const page = await browser.newPage();
    await page.goto(targetUrl, { waitUntil: "networkidle2" });

    // Fill company ID and submit
    await page.waitForSelector('#displayName', { visible: true, timeout: 15000 });
    await page.type('#displayName', 'tiketdotcom', { delay: 20 });
    await page.waitForSelector('button[type="submit"]', { visible: true, timeout: 15000 });
    await page.click('button[type="submit"]');

    // Fill username/password from env and submit login form
    const username = base64.decode(process.env.USER_NAME);
    const password = base64.decode(process.env.USER_PASSWORD);
    if (!username || !password) {
        console.warn("USER_NAME or USER_PASSWORD is not set in environment/.env");
    } else {
        await page.waitForSelector('input[name="username"]', { visible: true, timeout: 30000 });
        await page.type('input[name="username"]', username, { delay: 20 });
        await page.waitForSelector('input[name="password"]', { visible: true, timeout: 30000 });
        await page.type('input[name="password"]', password, { delay: 20 });

        await page.waitForSelector('button[type="submit"]', { visible: true, timeout: 15000 });
        await Promise.all([
            page.waitForNavigation({ waitUntil: "networkidle2" }).catch(() => { }),
            page.click('button[type="submit"]'),
        ]);
    }

    // Process all images: upload, fill fields, submit each
    try {
        const imagesDir = path.resolve(process.cwd(), 'images');
        if (fs.existsSync(imagesDir) && fs.statSync(imagesDir).isDirectory()) {
            const exts = new Set(['.png', '.jpg', '.jpeg', '.webp']);
            const files = fs.readdirSync(imagesDir)
                .filter((f) => exts.has(path.extname(f).toLowerCase()))
                .map((f) => path.join(imagesDir, f));

            if (files.length > 0) {
                // Pre-run: load and reconcile submitted list (local + server)
                let submitted = await loadSubmittedMapWithFetch(page, files, 45);
                for (const file of files) {
                    const key = makeImageKey(file);
                    if (submitted.has(key)) {
                        console.log(`[SKIP] already submitted: ${path.basename(file)}`);
                        continue;
                    }
                    const parsed = parseFromFilename(file);
                    if (parsed) {
                        console.log(`[FILENAME] ${path.basename(file)} -> date=${parsed.date}, amount=Rp ${Number(parsed.amount).toLocaleString('id-ID')}`);
                    } else {
                        console.log(`[FILENAME] ${path.basename(file)} -> date=N/A, amount=N/A`);
                    }

                    await withRetry('Navigate to form', async () => {
                        await page.goto(targetUrl, { waitUntil: 'networkidle2' });
                    }, 3, 1000);

                    await withRetry('Select Parking Claim', async () => {
                        await selectParkingClaim(page);
                    }, 3, 1000);

                    await withRetry('Upload file', async () => {
                        await page.waitForSelector('button.attachment-browse', { visible: true, timeout: 20000 });
                        const chooserPromise = page.waitForFileChooser({ timeout: 3000 }).catch(() => null);
                        await page.click('button.attachment-browse');
                        const chooser = await chooserPromise;
                        if (chooser && chooser.accept) {
                            await chooser.accept([file]);
                        } else {
                            const input = await page.$('input[type="file"]');
                            if (input && input.setInputFiles) {
                                try { await input.setInputFiles([]); } catch (_) { }
                                await input.setInputFiles([file]);
                            } else if (input && input.uploadFile) {
                                await input.uploadFile(file);
                            } else {
                                throw new Error('No file input available to upload');
                            }
                        }
                    }, 3, 1000);

                    if (parsed && parsed.date) {
                        await withRetry('Set receipt date', async () => {
                            const ok = await selectDateInBsDatepicker(page, '#reimbursement-entry-form-receipt-date', parsed.date);
                            if (!ok) await fillDateField(page, 'input[placeholder="Pilih tanggal kuintansi"]', parsed.date);
                        }, 3, 800);
                    }

                    if (parsed && parsed.amount) {
                        await withRetry('Set claimed amount', async () => {
                            await fillCurrencyAmount(page, '#reimbursement-entry-form-claimed-amount', parsed.amount);
                        }, 3, 800);
                    }

                    await withRetry('Select kategori', async () => {
                        let ok = await selectNgById(page, 'reimbursement-entry-form-category', 'Motorcycle');
                        if (!ok) ok = await selectNgOptionAnywhere(page, 'Motorcycle');
                        if (!ok) throw new Error('Kategori Motorcycle not found');
                    }, 3, 800);

                    // Submit then continue to next
                    try {
                        await page.click('#reimbursement-entry-form-save');
                        submitted.add(makeImageKey(file));
                        saveSubmittedMap(submitted);
                        await page.waitForNavigation({ waitUntil: "networkidle2" }).catch(() => { });
                    } catch (e) {
                        console.warn('Submit failed for', path.basename(file), e);
                    }
                }

                // Post-run: reconcile again so file reflects server truth
                try {
                    await reconcileSubmittedList(page, files, 45);
                } catch (e) {
                    console.warn('Post-run reconcile failed:', e && e.message ? e.message : e);
                }
            } else {
                console.warn('No images found in ./images');
            }
        } else {
            console.warn('Images directory not found at ./images');
        }
    } catch (err) {
        console.error('Failed reading images directory:', err);
    }

    console.log('Opened Puppeteer in headful mode:', targetUrl);
    // Intentionally do not close the browser to allow manual interaction
})().catch((error) => {
    console.error('Failed to launch Puppeteer:', error);
    process.exit(1);
});
