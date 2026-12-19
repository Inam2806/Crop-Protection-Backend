"""Explicit single-recipient message test (only runs when --send is passed).

Requires an open WhatsApp 24-hour service window for session text messages.
For template mode use the camera flow with a configured approved template.
"""
import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name('.env'))
from meta_alerts import AlertSettings, MetaNotifier


def main():
    parser = argparse.ArgumentParser(description='Test Meta WhatsApp Cloud API')
    parser.add_argument('--send', action='store_true', help='Explicitly submit one test text message')
    args = parser.parse_args()
    cfg = AlertSettings.from_env()
    if cfg.problems():
        parser.error('; '.join(cfg.problems()))
    if not cfg.enabled:
        parser.error('Set META_ALERTS_ENABLED=true in backend/.env')
    if cfg.mode != 'session':
        parser.error('Use META_MESSAGE_MODE=session for this text test; template test uses /detect')
    print('Provider: Meta WhatsApp Cloud API | recipients:', len(cfg.recipients))
    print('Mode:', cfg.mode, '| Graph version:', cfg.graph_version)
    if not args.send:
        print('No message sent. Add --send to explicitly send ONE test message to the first META_TO recipient.')
        return
    notifier = MetaNotifier(cfg)
    answer = notifier._post_message({
        'messaging_product': 'whatsapp', 'recipient_type': 'individual',
        'to': cfg.recipients[0].lstrip('+'), 'type': 'text',
        'text': {'preview_url': False,
                 'body': 'Crop Protection System Meta API test. This is a test message.'},
    })
    print('Meta API accepted request:', answer['id'])
    print('Note: API acceptance is not confirmed delivery. Check your phone / Meta webhooks.')


if __name__ == '__main__':
    main()
