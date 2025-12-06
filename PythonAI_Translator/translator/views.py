from django.shortcuts import render
from .ml import translate_sentence, add_training_example


def index(request):
    src_text = ""
    tgt_text = ""
    message = ""

    if request.method == "POST":
        src_text = request.POST.get("src_text", "").strip()
        tgt_text = request.POST.get("tgt_text", "").strip()
        action = request.POST.get("action")
        if action == "find":
            if src_text:
                tgt_text = translate_sentence(src_text)
        elif action == "send":
            if src_text and tgt_text:
                add_training_example(src_text, tgt_text)
                message = "Cütlük sisteme əlavə olundu, model yenidən train olundu."
            else:
                message = "Həm EN, həm AZ sahələrini doldur."

    context = {
        "src_text": src_text,
        "tgt_text": tgt_text,
        "message": message,
    }
    return render(request, "translator/index.html", context)
