import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md', slug: '',      part: 'Overview', short: '课程总览与高效 AI 版图',  title: 'MIT 6.5940：TinyML & Efficient AI Computing（Fall 2026 中文双版本）', subtitle: '韩松教授（MIT HAN Lab）2026 秋季最新课程：全部 20 讲逐讲双版本精研 + Lab 1 GPU 源码实战 + 100 张原版讲义图示', group: '课程总览' },
  { file: 'lec01.md', slug: 'lec01', part: 'Lec 01',   short: 'L01 导论与高效计算全景',  title: 'Lecture 01：导论——从 TinyML 到高效大语言模型计算',                  subtitle: '算力增长剪刀差、模型效率全栈优化路线图与 MIT 6.5940 2026 课程体系', group: '模块 I · 压缩与高效设计（L01–L09）' },
  { file: 'lec02.md', slug: 'lec02', part: 'Lec 02',   short: 'L02 神经网络计算基础',    title: 'Lecture 02：神经网络基础——MACs、参数量、内存带宽与延迟分析',         subtitle: '卷积/线性/注意力算子复杂度、Roofline 与理论 FLOPs ≠ 实测延迟', group: '模块 I · 压缩与高效设计（L01–L09）' },
  { file: 'lec03.md', slug: 'lec03', part: 'Lec 03',   short: 'L03 剪枝与稀疏化（上）',  title: 'Lecture 03：模型剪枝 I——粒度、重要性准则与结构化/非结构化稀疏',       subtitle: 'Fine-grained / Pattern / N:M（2:4）/ Channel 剪枝与权重幅值/梯度度量', group: '模块 I · 压缩与高效设计（L01–L09）' },
  { file: 'lec04.md', slug: 'lec04', part: 'Lec 04',   short: 'L04 剪枝与稀疏加速（下）',title: 'Lecture 04：模型剪枝 II——剪枝比例分配、微调与稀疏硬件加速',         subtitle: 'AMC 自动剪枝、彩票假说、CSR/CSC 稀疏编码与 NVIDIA 2:4 Sparse Tensor Core', group: '模块 I · 压缩与高效设计（L01–L09）' },
  { file: 'lec05.md', slug: 'lec05', part: 'Lec 05',   short: 'L05 模型量化（上）',      title: 'Lecture 05：模型量化 I——数值表示、K-Means 码本与线性仿射量化',       subtitle: 'FP32/FP16/BF16/FP8/INT8/INT4、对称与非对称量化、Scale/Zero-Point 数学', group: '模块 I · 压缩与高效设计（L01–L09）' },
  { file: 'lec06.md', slug: 'lec06', part: 'Lec 06',   short: 'L06 模型量化（下）',      title: 'Lecture 06：模型量化 II——PTQ 校准、QAT（STE）与极低比特量化',       subtitle: 'KL 散度/MinMax/MSE 校准、BatchNorm 折叠、FakeQuant 与二值/三值/分组量化', group: '模块 I · 压缩与高效设计（L01–L09）' },
  { file: 'lec07.md', slug: 'lec07', part: 'Lec 07',   short: 'L07 神经架构搜索（上）',  title: 'Lecture 07：神经架构搜索（NAS）I——搜索空间、搜索策略与评估效率',     subtitle: 'RL/进化/可微搜索（DARTS）、Weight Sharing 与硬件延迟查表代理模型', group: '模块 I · 压缩与高效设计（L01–L09）' },
  { file: 'lec08.md', slug: 'lec08', part: 'Lec 08',   short: 'L08 神经架构搜索（下）',  title: 'Lecture 08：神经架构搜索（NAS）II——ProxylessNAS 与 Once-for-All',    subtitle: '硬件感知直搜、渐进式收缩超网（OFA）一次训练多端部署与低成本碳排', group: '模块 I · 压缩与高效设计（L01–L09）' },
  { file: 'lec09.md', slug: 'lec09', part: 'Lec 09',   short: 'L09 知识蒸馏与高效结构',  title: 'Lecture 09：知识蒸馏（KD）与紧凑高效神经网络设计',                   subtitle: 'Logit 软标签温度缩放、特征层/注意力蒸馏、MobileNet 与深度可分离卷积', group: '模块 I · 压缩与高效设计（L01–L09）' },
  { file: 'lec10.md', slug: 'lec10', part: 'Lec 10',   short: 'L10 MCUNet 与微控制器 AI',title: 'Lecture 10：MCUNet——256 KB SRAM 微控制器上的深度学习系统设计',       subtitle: 'TinyNAS 内存瓶颈调度、Patch-by-Patch 推理与微控制器端侧训练（On-Device）', group: '模块 II · 端侧引擎与 LLM 系统（L10–L15）' },
  { file: 'lec11.md', slug: 'lec11', part: 'Lec 11',   short: 'L11 TinyEngine 推理引擎', title: 'Lecture 11：TinyEngine——内存感知编译、代码生成与端侧算子融合',       subtitle: '编译期内存规划替代解释器开销、In-place Depthwise Conv 与 SIMD 展开', group: '模块 II · 端侧引擎与 LLM 系统（L10–L15）' },
  { file: 'lec12.md', slug: 'lec12', part: 'Lec 12',   short: 'L12 Transformer 与 LLM',  title: 'Lecture 12：Transformer 与大语言模型（LLM）系统计算特征剖析',        subtitle: 'Prefill 算力受限 vs Decode 带宽受限、KV Cache 增长与 LLM 量化异常值', group: '模块 II · 端侧引擎与 LLM 系统（L10–L15）' },
  { file: 'lec13.md', slug: 'lec13', part: 'Lec 13',   short: 'L13 LLM 高效推理部署',    title: 'Lecture 13：LLM 高效部署——SmoothQuant、AWQ、QServe 与投机解码',      subtitle: '激活异常值迁移、权重通道保护（AWQ）、W4A8KV4 与 TinyChat/vLLM 系统优化', group: '模块 II · 端侧引擎与 LLM 系统（L10–L15）' },
  { file: 'lec14.md', slug: 'lec14', part: 'Lec 14',   short: 'L14 LLM 后训练与微调',    title: 'Lecture 14：LLM 后训练高效系统——PEFT / LoRA、QLoRA 与对齐优化',      subtitle: '参数高效微调显存账本、低比特后训练与高效推理强化学习（RL/GRPO）系统', group: '模块 II · 端侧引擎与 LLM 系统（L10–L15）' },
  { file: 'lec15.md', slug: 'lec15', part: 'Lec 15',   short: 'L15 长上下文 LLM 系统',   title: 'Lecture 15：长上下文 LLM——StreamingLLM、稀疏注意力与 KV 压缩',       subtitle: 'Attention Sinks、无限长度流式推理、DuoAttention/Quest 与 Ring Attention', group: '模块 II · 端侧引擎与 LLM 系统（L10–L15）' },
  { file: 'lec16.md', slug: 'lec16', part: 'Lec 16',   short: 'L16 视觉 Transformer',    title: 'Lecture 16：高效视觉 Transformer（ViT）与多模态模型加速',             subtitle: 'Token 剪枝/合并、线性注意力（EfficientViT）、高分辨率 VLM 与视觉编码优化', group: '模块 III · 多模态、扩散与分布式（L16–L20 + Lab）' },
  { file: 'lec17.md', slug: 'lec17', part: 'Lec 17',   short: 'L17 扩散模型加速（上）',  title: 'Lecture 17：高效扩散模型 I——少步采样、蒸馏与稀疏特征复用',           subtitle: 'DDIM/DPM-Solver、一致性蒸馏、SIGE 空间稀疏编辑与 DiT 架构计算特征', group: '模块 III · 多模态、扩散与分布式（L16–L20 + Lab）' },
  { file: 'lec18.md', slug: 'lec18', part: 'Lec 18',   short: 'L18 扩散模型加速（下）',  title: 'Lecture 18：高效扩散模型 II——SVDQuant、线性 DiT（SANA）与视频生成',  subtitle: '低秩分支吸收离群值（Nunchaku/SVDQuant）、4-bit 扩散量化与分布式并行推理', group: '模块 III · 多模态、扩散与分布式（L16–L20 + Lab）' },
  { file: 'lec19.md', slug: 'lec19', part: 'Lec 19',   short: 'L19 分布式训练（上）',    title: 'Lecture 19：分布式训练 I——数据并行、集合通信与 ZeRO 显存切分',       subtitle: 'Ring AllReduce、梯度压缩（DGC）、ZeRO-1/2/3 与大 Batch 线性学习率缩放', group: '模块 III · 多模态、扩散与分布式（L16–L20 + Lab）' },
  { file: 'lec20.md', slug: 'lec20', part: 'Lec 20',   short: 'L20 分布式训练（下）',    title: 'Lecture 20：分布式训练 II——张量并行、流水线并行与 3D/序列并行',      subtitle: 'Megatron-LM TP、GPipe/1F1B 气泡分析、通信重叠与万卡集群效率工程', group: '模块 III · 多模态、扩散与分布式（L16–L20 + Lab）' },
  { file: 'lab1.md',  slug: 'lab1',  part: 'Lab 1',    short: 'Lab 1 GPU 基础与源码',    title: 'Lab 1 源码精解：GPU 基础、性能剖析与矩阵/算子高效实现实战',          subtitle: 'Fall 2026 官方 `lab1_gpu_basics` 全源码逐行解析、实验思路与优化剖析', group: '模块 III · 多模态、扩散与分布式（L16–L20 + Lab）' }
];

const UPSTREAM_URL = 'https://hanlab.mit.edu/courses/2026-fall-65940';
const REPO_URL = 'https://github.com/Seanium/mit-65940-2026-cn';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[((?:[^\[\]]|\[[^\]]*\])*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\b([^>]*?)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2] + m[3], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : null;
  const nextHref = next ? `${editionPrefix}${next.slug}/` : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '讲义精译版'} · MIT 6.5940 (2026)</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">MIT 6.5940 (Fall 2026)<span>${isGuide ? '交互精学版' : '讲义精译版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">讲义精译版</a>
      </nav>
      <a class="icon-btn" href="${UPSTREAM_URL}" target="_blank" rel="noopener">课程官网 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · ${isGuide ? '交互精学版' : '讲义精译版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原课：<a href="${UPSTREAM_URL}" target="_blank" rel="noopener">MIT 6.5940 · Prof. Song Han (Fall 2026) ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至讲义精译版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一节 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一节 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  ${isGuide ? `<script src="${assetPrefix}assets/widgets.js"></script>` : ''}
</body>
</html>`;
}

function build() {
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let fullCount = 0, guideCount = 0;

  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const fullPath = path.join(CONTENT_DIR, ch.file);
    if (fs.existsSync(fullPath)) {
      const raw = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
      const assetPrefix = ch.slug === '' ? './' : '../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'full'));
      fullCount++;
    }
    const guidePath = path.join(GUIDE_DIR, ch.file);
    if (fs.existsSync(guidePath)) {
      const raw = stripFrontmatter(fs.readFileSync(guidePath, 'utf8'));
      const assetPrefix = ch.slug === '' ? '../' : '../../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? path.join(OUT_DIR, 'guide') : path.join(OUT_DIR, 'guide', ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'guide'));
      guideCount++;
    }
  }
  console.log(`Built Full: ${fullCount}/${CHAPTERS.length} | Guide: ${guideCount}/${CHAPTERS.length}`);
}

build();
