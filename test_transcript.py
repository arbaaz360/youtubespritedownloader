from batch_transcript_downloader import download_transcripts_from_list
with open('test_links.txt', 'w') as f:
    f.write('https://www.youtube.com/watch?v=dQw4w9WgXcQ\n')
download_transcripts_from_list('test_links.txt', 'test_out', workers=1, log_callback=print)
