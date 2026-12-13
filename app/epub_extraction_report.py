"""Bounded import snapshots; no source rewriting or publication authority."""
import hashlib
import json


MAX_REPORT_ROWS_BYTES = 128 * 1024
MAX_REPORT_FIELD_CHARS = 512


class EpubExtractionReport:
    def __init__(self, archive_bytes):
        self.source_sha256 = hashlib.sha256(archive_bytes).hexdigest()
        self.rows = []
        self.row_bytes = 0
        self.omitted_rows = 0
        self.omitted_rows_by_kind = {}
        # Merge updates dropped because the detail group had no room left.
        # Kept apart from ``omitted_rows`` so a merge is not miscounted as a
        # missing row; ``detail_complete`` still turns false for either.
        self.omitted_detail_updates = 0
        self.row_bytes_by_group = {'identity': 0, 'detail': 0}
        # One recovery row per full ``(href, member)`` pair. Rows store the
        # display form (fields may be shortened), so the untruncated pair is
        # kept here: matching display strings would split a long href into two
        # rows (the shortened row never equals the full argument).
        self._resource_recovery_rows = {}
        # Set only when hidden omission actually applied to an included
        # resource, so a hidden-free or non-XHTML book keeps origin/main's
        # content_policy instead of claiming a policy it never exercised.
        self.html_hidden_omitted = False
        self.non_linear_skipped = False

    def note_html_hidden_omitted(self):
        """Record that hidden omission applied to an included resource."""
        self.html_hidden_omitted = True

    @staticmethod
    def _row_size(row):
        """Serialized size used by both admission and merge accounting.

        Two bytes cover the ``", "`` separator the rows list adds per row, so
        the sum of admitted sizes stays a truthful bound on the final JSON.
        """
        return len(json.dumps(row, ensure_ascii=False).encode('utf-8')) + 2

    def _row_fits(self, group, size):
        """Whether ``size`` more bytes keep the group and whole report in budget."""
        return (self.row_bytes_by_group[group] + size <= MAX_REPORT_ROWS_BYTES // 2
                and self.row_bytes + size <= MAX_REPORT_ROWS_BYTES)

    def apply_row(self, kind, **values):
        if kind == 'spine' and values.get('reason') == 'non_linear_spine_item':
            self.non_linear_skipped = True
        row = {'kind': kind}
        truncated = []
        for name, value in values.items():
            if isinstance(value, str) and len(value) > MAX_REPORT_FIELD_CHARS:
                value = value[:MAX_REPORT_FIELD_CHARS]
                truncated.append(name)
            row[name] = value
        if truncated:
            row['truncated_fields'] = truncated
        size = self._row_size(row)
        group = 'identity' if kind in {'package', 'spine'} else 'detail'
        if not self._row_fits(group, size):
            self.omitted_rows += 1
            self.omitted_rows_by_kind[kind] = self.omitted_rows_by_kind.get(kind, 0) + 1
        else:
            self.rows.append(row)
            self.row_bytes += size
            self.row_bytes_by_group[group] += size

    def apply_resource_recovery(self, *, context, href, member,
                                reason='normalized_full_path', **values):
        """Record one recovery row per ``(href, member)`` with its contexts.

        The same archive member can be resolved from several places (a
        navigation document that is also a spine entry, or a navigation target
        that is also a spine chapter). One row with a ``contexts`` list keeps
        consumer tallies from double-counting it. The list records contexts
        admitted within the report budget.

        Merging is keyed by the *untruncated* ``(href, member)`` pair.
        ``apply_row`` shortens strings for display, and comparing those
        display values would miss the earlier row whenever an href is longer
        than :data:`MAX_REPORT_FIELD_CHARS`; truncation must not decide
        identity.
        """
        key = (href, member)
        row = self._resource_recovery_rows.get(key)
        if row is not None:
            before = self._row_size(row)
            # Build the merge on a copy: a rejected update must leave the
            # admitted row and its truncation report untouched. The contexts
            # and truncated_fields lists are copied too, because a shallow
            # dict copy would otherwise mutate them before the budget check.
            candidate = dict(row)
            candidate['contexts'] = list(row.get('contexts', []))
            if 'truncated_fields' in row:
                candidate['truncated_fields'] = list(row['truncated_fields'])
            if context not in candidate['contexts']:
                candidate['contexts'].append(context)
            for name, value in values.items():
                if value is None or candidate.get(name) is not None:
                    continue
                if isinstance(value, str) and len(value) > MAX_REPORT_FIELD_CHARS:
                    value = value[:MAX_REPORT_FIELD_CHARS]
                    truncated = candidate.setdefault('truncated_fields', [])
                    if name not in truncated:
                        truncated.append(name)
                candidate[name] = value
            delta = self._row_size(candidate) - before
            if delta == 0:
                return
            if not self._row_fits('detail', delta):
                # The row stays as admitted; count the dropped detail so the
                # report never claims completeness the bytes cannot back.
                self.omitted_detail_updates += 1
                return
            row.clear()
            row.update(candidate)
            self.row_bytes += delta
            self.row_bytes_by_group['detail'] += delta
            return
        before_rows = len(self.rows)
        self.apply_row('resource_recovery', contexts=[context], href=href,
                       member=member, reason=reason, **values)
        if len(self.rows) > before_rows:
            self._resource_recovery_rows[key] = self.rows[-1]

    def get_report(self, text):
        content_policy = ('spine_order; style_script_title_not_spoken; '
                          + ('html_hidden_not_spoken; ' if self.html_hidden_omitted else '')
                          + ('non_linear_spine_item_not_spoken; ' if self.non_linear_skipped else '')
                          + 'navigation_document_not_spoken; no_front_back_matter_exclusion')
        return {
            'schema_version': 1,
            'source_sha256': self.source_sha256,
            'extracted_text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
            'extracted_characters': len(text),
            'identity_scope': 'captured_archive_and_import_text_not_current_editor',
            'normalization': 'existing_invisible_character_space_and_blank_line_normalization',
            'title_policy': 'navigation_label_when_not_already_near_target; no_html_title_or_generated_title',
            'content_policy': content_policy,
            'formatting': 'plain_text_only; emphasis_not_attached; xhtml_uses_tolerant_html_parser',
            'rows': list(self.rows),
            'omitted_rows': self.omitted_rows,
            'omitted_rows_by_kind': dict(self.omitted_rows_by_kind),
            'omitted_detail_updates': self.omitted_detail_updates,
            'detail_complete': (not self.omitted_rows
                                and not self.omitted_detail_updates
                                and not any('truncated_fields' in row for row in self.rows)),
            'resource_text_digest_scope': 'after_navigation_title_insertion_strip_and_normalization',
        }
