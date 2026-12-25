// Contracts for the recovery read and session export evidence routes.
interface ScriptRecoveryStatus {
    recoverable: boolean;
    start_over_required?: boolean;
    failed_pass?: string | null;
    detail?: object | string | null;
    legacy_confirmation?: { checkpoint_token: string; book_token: string };
}

interface ExportQualityInterval { start_seconds: number; end_seconds: number }
interface ExportQualityChapterDiagnostic {
    kind: 'chapter';
    chapter: number;
    expected_start_seconds: number;
    expected_end_seconds: number;
    actual_start_seconds: number | null;
    actual_end_seconds: number | null;
}
interface ExportQualityReport {
    task: string;
    status: string;
    file?: string;
    member?: string;
    stage?: string;
    reason?: string;
    seconds?: number;
    verification_scope?: string;
    tracks_checked?: number;
    members_checked?: number;
    track_summaries?: { file: string; frames: number; sample_rate: number; channels: number }[];
    track_summaries_abbreviated?: boolean;
    expected_format?: string;
    expected_frames?: number;
    decoded_frames?: number;
    sample_rate?: number;
    channels?: number;
    chapters_checked?: number;
    tags_checked?: number;
    duration_delta_seconds?: number;
    duration_tolerance_seconds?: number;
    unexpected_silence_count?: number;
    options?: { reject_unexpected_silence: boolean; silence_dbfs: number; max_unexpected_silence_seconds: number };
    unexpected_silence_ranges?: ExportQualityInterval[];
    longest_unexpected_silence?: ExportQualityInterval | null;
    diagnostics_abbreviated?: boolean;
    diagnostics?: ExportQualityChapterDiagnostic[];
    sha256?: string;
}
interface ExportQualityEvidence {
    book_token: string;
    reports: ExportQualityReport[];
    rejected_attempts: ExportQualityReport[];
    attempts: { task: string; status: string; completed_files: number }[];
    unavailable: number;
    reports_per_task_limit: number;
    rejections_per_task_limit: number;
}

interface APIContract {
    get(path: '/api/generate_script/recovery' | '/api/generate_script/recovery?include_detail=true', options?: ApiRequestOptions): Promise<ScriptRecoveryStatus>;
    get(path: `/api/export_quality?expected_book_token=${string}`, options?: ApiRequestOptions): Promise<ExportQualityEvidence>;
}
interface Document {
    getElementById(id: 'export-quality-noise' | 'export-quality-gap' | 'export-quality-reject'): HTMLInputElement;
    getElementById(id: 'export-quality-reports' | 'export-quality-status'): HTMLElement;
}
declare let chunkSnapshotBookToken: string | null;
declare let chunkSnapshotBook: string | null;
declare let currentBookFilename: string;
declare function joinUiSentences(parts: string[], locale?: string): string;
