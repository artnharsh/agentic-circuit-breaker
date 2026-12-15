import { useEffect, useMemo, useState } from "react";
import { ArrowUpRight, Database, FileText, Plus, Search } from "lucide-react";
import {
  addCorpusDocument,
  fetchCorpus,
  type BenchmarkSampleItem,
  type CorpusDocumentItem,
} from "../services/api";

interface DatasetsViewProps {
  samples: BenchmarkSampleItem[];
  isLoadingSamples: boolean;
  selectedSampleId: string | null;
  onSelectSample: (sample: BenchmarkSampleItem) => void;
}

export function DatasetsView({
  samples,
  isLoadingSamples,
  selectedSampleId,
  onSelectSample,
}: DatasetsViewProps) {
  const [labelFilter, setLabelFilter] = useState<"all" | "thrashing" | "normal">("all");
  const [searchTerm, setSearchTerm] = useState("");

  const [docs, setDocs] = useState<CorpusDocumentItem[]>([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [filename, setFilename] = useState("");
  const [content, setContent] = useState("");
  const [corpusError, setCorpusError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const loadCorpus = async () => {
    try {
      const res = await fetchCorpus();
      setDocs(res.documents);
      setTotalChunks(res.total_chunks);
    } catch (err) {
      setCorpusError(err instanceof Error ? err.message : "Failed to load corpus");
    }
  };

  useEffect(() => {
    void loadCorpus();
  }, []);

  const filteredSamples = useMemo(() => {
    return samples.filter((s) => {
      if (labelFilter !== "all" && s.label !== labelFilter) return false;
      if (searchTerm.trim()) {
        const needle = searchTerm.toLowerCase();
        return (
          s.query.toLowerCase().includes(needle) ||
          s.source_file.toLowerCase().includes(needle)
        );
      }
      return true;
    });
  }, [samples, labelFilter, searchTerm]);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!filename.trim() || content.trim().length < 10) return;
    setSaving(true);
    setCorpusError(null);
    try {
      await addCorpusDocument({ filename: filename.trim(), content: content.trim() });
      setFilename("");
      setContent("");
      await loadCorpus();
    } catch (err) {
      setCorpusError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      {/* Real Repository Evaluation Queries */}
      <section
        aria-labelledby="datasets-list-heading"
        className="bento-card flex flex-col rounded-3xl p-5 lg:col-span-7"
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 id="datasets-list-heading" className="font-heading text-base font-medium text-white">
              Evaluation Datasets ({filteredSamples.length})
            </h2>
            <p className="text-xs text-[#94A3B8]">
              Loaded live from MuSiQue and adversarial JSONL files on disk
            </p>
          </div>

          <div className="flex gap-1.5">
            {(["all", "thrashing", "normal"] as const).map((lbl) => (
              <button
                key={lbl}
                type="button"
                onClick={() => setLabelFilter(lbl)}
                aria-pressed={labelFilter === lbl}
                className={`cursor-pointer rounded-full px-3 py-1 text-xs font-medium capitalize transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white ${
                  labelFilter === lbl
                    ? "bg-white text-[#090B10]"
                    : "bg-white/[0.06] text-[#CBD5E1] hover:bg-white/[0.12]"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <label className="relative mb-3 block">
          <span className="sr-only">Filter benchmark queries</span>
          <Search
            className="pointer-events-none absolute top-1/2 left-3.5 h-3.5 w-3.5 -translate-y-1/2 text-[#94A3B8]"
            aria-hidden={true}
          />
          <input
            type="text"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="Search MuSiQue or adversarial prompts..."
            className="w-full rounded-full border border-white/12 bg-black/35 py-2 pr-4 pl-9 text-xs text-white placeholder-[#94A3B8]/60 focus:border-white/35 focus:outline-none"
          />
        </label>

        <div className="max-h-[480px] flex-1 space-y-2 overflow-y-auto pr-1">
          {isLoadingSamples ? (
            <div className="rounded-2xl border border-dashed border-white/10 p-6 text-center text-xs text-[#94A3B8]">
              Loading benchmark files from backend...
            </div>
          ) : filteredSamples.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-white/10 p-6 text-center text-xs text-[#94A3B8]">
              No matching samples found.
            </div>
          ) : (
            filteredSamples.map((s) => {
              const active = selectedSampleId === s.sample_id;
              return (
                <button
                  key={s.sample_id}
                  type="button"
                  onClick={() => onSelectSample(s)}
                  className={`flex w-full cursor-pointer items-start justify-between gap-3 rounded-2xl border p-3.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white ${
                    active
                      ? "border-white/30 bg-white/[0.12]"
                      : "border-transparent bg-white/[0.04] hover:border-white/10 hover:bg-white/[0.08]"
                  }`}
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-[11px]">
                      <span
                        className={`rounded-full px-2 py-0.5 font-medium ${
                          s.label === "thrashing"
                            ? "bg-amber-500/20 text-amber-200"
                            : "bg-emerald-500/20 text-emerald-200"
                        }`}
                      >
                        {s.label}
                      </span>
                      <span className="inline-flex items-center gap-1 text-[#94A3B8]">
                        <FileText className="h-3 w-3" aria-hidden={true} />
                        {s.source_file.split("/").pop()}
                      </span>
                      {s.context_docs_count > 0 && (
                        <span className="rounded-full bg-white/[0.08] px-2 py-0.5 text-[#CBD5E1]">
                          {s.context_docs_count} context docs
                        </span>
                      )}
                    </div>
                    <p className="text-xs leading-relaxed text-white">{s.query}</p>
                  </div>

                  <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-white/[0.08] px-2.5 py-1 text-[11px] font-medium text-white">
                    Load
                    <ArrowUpRight className="h-3 w-3" aria-hidden={true} />
                  </span>
                </button>
              );
            })
          )}
        </div>
      </section>

      {/* Local Indexed RAG Corpus Card */}
      <section
        aria-labelledby="corpus-panel-heading"
        className="bento-card flex flex-col justify-between rounded-3xl p-5 lg:col-span-5"
      >
        <div>
          <div className="mb-3 flex items-center gap-2">
            <Database className="h-4 w-4 text-emerald-300" aria-hidden={true} />
            <h2 id="corpus-panel-heading" className="font-heading text-base font-medium text-white">
              Local RAG Corpus ({docs.length} docs · {totalChunks} chunks)
            </h2>
          </div>

          {corpusError && (
            <div className="mb-3 rounded-2xl border border-rose-400/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
              {corpusError}
            </div>
          )}

          <div className="mb-4 max-h-48 space-y-2 overflow-y-auto pr-1">
            {docs.map((doc) => (
              <div
                key={doc.source}
                className="rounded-2xl border border-white/10 bg-white/[0.04] p-3 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-medium text-white">{doc.source}</span>
                  <span className="font-mono-num text-emerald-300">{doc.chunk_count} chunks</span>
                </div>
                <p className="mt-1 truncate text-[11px] text-[#94A3B8]">
                  {doc.sections.join(" · ") || "Overview"}
                </p>
              </div>
            ))}
          </div>
        </div>

        <form onSubmit={handleUpload} className="space-y-2.5 border-t border-white/10 pt-4">
          <h3 className="font-heading text-sm font-medium text-white">
            Index New Knowledge Document
          </h3>
          <input
            type="text"
            aria-label="Corpus filename"
            value={filename}
            onChange={(e) => setFilename(e.target.value)}
            placeholder="e.g. compliance_2026.md"
            className="w-full rounded-xl border border-white/12 bg-black/35 px-3 py-2 text-xs text-white placeholder-[#94A3B8]/60 focus:border-white/35 focus:outline-none"
          />
          <textarea
            rows={4}
            aria-label="Corpus content"
            value={content}
            onChange={(e) => setContent(e.target.value)}
            placeholder="# Document Heading&#10;&#10;Paste markdown or plain text content..."
            className="w-full rounded-2xl border border-white/12 bg-black/35 px-3 py-2 text-xs text-white placeholder-[#94A3B8]/60 focus:border-white/35 focus:outline-none"
          />
          <button
            type="submit"
            disabled={saving || !filename.trim() || content.trim().length < 10}
            className="inline-flex min-h-[40px] w-full cursor-pointer items-center justify-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-semibold text-[#090B10] transition-colors hover:bg-white/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white disabled:opacity-40"
          >
            <Plus className="h-3.5 w-3.5" aria-hidden={true} />
            {saving ? "Indexing Document..." : "Add to RAG Index"}
          </button>
        </form>
      </section>
    </div>
  );
}
