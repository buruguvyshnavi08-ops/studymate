from gtts import gTTS
import os

def text_to_speech(answer, output_file="answer.mp3"):
    tts = gTTS(text=answer, lang="en")
    tts.save(output_file)
    return output_file
