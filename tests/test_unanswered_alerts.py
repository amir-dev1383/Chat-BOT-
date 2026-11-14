import os
import unittest
from unittest.mock import patch, MagicMock

os.environ.setdefault('APP_SECRET_KEY', 'unit-test-secret-key-not-for-production-123456')
import app as a


class UnansweredAlertTests(unittest.TestCase):
    def test_new_candidate_and_alert_commit_together(self):
        with a.app.test_request_context('/'), patch.object(a, 'db_fetchone', side_effect=[None, None]), patch.object(a, 'db_execute') as execute, patch.object(a, 'db_commit') as commit:
            a.queue_knowledge_candidate('سؤال تازه', 'سوال تازه')
            self.assertEqual(execute.call_count, 2)
            self.assertIn('knowledge_candidates', execute.call_args_list[0].args[0])
            self.assertIn('chat_alerts', execute.call_args_list[1].args[0])
            self.assertEqual(execute.call_args_list[1].args[1]['source_question'], 'سؤال تازه')
            commit.assert_called_once()

    def test_repeat_does_not_duplicate_candidate_or_open_alert(self):
        with a.app.test_request_context('/'), patch.object(a, 'db_fetchone', side_effect=[{'id': 7, 'question': 'سؤال'}, {'id': 9}]), patch.object(a, 'db_execute') as execute, patch.object(a, 'db_commit'):
            a.queue_knowledge_candidate('سوال', 'سوال')
            execute.assert_not_called()

    def test_existing_candidate_without_alert_gets_one(self):
        with a.app.test_request_context('/'), patch.object(a, 'db_fetchone', side_effect=[{'id': 7, 'question': 'سؤال'}, None]), patch.object(a, 'db_execute') as execute, patch.object(a, 'db_commit'):
            a.queue_knowledge_candidate('سوال', 'سوال')
            execute.assert_called_once()
            self.assertIn('chat_alerts', execute.call_args.args[0])

    def test_alert_failure_does_not_commit_candidate(self):
        with a.app.test_request_context('/'), patch.object(a, 'db_fetchone', return_value=None), patch.object(a, 'db_execute'), patch.object(a, 'create_chat_alert', side_effect=RuntimeError('storage failed')), patch.object(a, 'db_commit') as commit:
            with self.assertRaises(RuntimeError):
                a.queue_knowledge_candidate('سؤال', 'سوال')
            commit.assert_not_called()

    def test_faq_form_prefills_question_from_alert(self):
        with a.app.test_request_context('/admin/faq?source_alert_id=9'), patch.object(a, 'db_fetchone', return_value={'source_question': 'سؤال بی‌پاسخ'}), patch.object(a, 'db_fetchall', return_value=[]), patch.object(a, 'render_template', return_value='form') as render:
            a.admin_faq.__wrapped__()
            self.assertEqual(render.call_args.kwargs['source_question'], 'سؤال بی‌پاسخ')
            self.assertEqual(render.call_args.kwargs['source_alert_id'], 9)

    def test_saving_faq_resolves_alert_and_pending_candidate(self):
        result = MagicMock()
        result.scalar.return_value = 42
        with a.app.test_request_context('/admin/faq', method='POST', data={'source_alert_id':'9', 'question':'سؤال اصلاح‌شده', 'answer':'پاسخ تأییدشده', 'category':'حسابداری'}), patch.object(a, 'db_fetchone', return_value={'source_question':'سؤال اصلی'}), patch.object(a, 'db_execute', return_value=result) as execute, patch.object(a, 'db_commit') as commit, patch.object(a, 'resolve_module_id', return_value=1), patch.object(a, 'record_activity'), patch.object(a.faq_vector_engine, 'invalidate_cache') as invalidate:
            a.admin_faq.__wrapped__()
            sql = '\n'.join(call.args[0] for call in execute.call_args_list)
            self.assertIn('INSERT INTO dbo.knowledge_base', sql)
            self.assertIn("status=N'resolved'", sql)
            self.assertIn('UPDATE dbo.knowledge_candidates', sql)
            commit.assert_called_once()
            invalidate.assert_called_once()
