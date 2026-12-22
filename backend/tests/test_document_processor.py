import pytest

from document_processor import DocumentProcessor


@pytest.fixture
def processor():
    # Same settings as config.py
    return DocumentProcessor(chunk_size=800, chunk_overlap=100)


# --- process_course_document ------------------------------------------------

def test_parses_course_metadata(processor, sample_course_file):
    course, _ = processor.process_course_document(str(sample_course_file))
    assert course.title == "Building Testable Apps"
    assert course.course_link == "https://example.com/course"
    assert course.instructor == "Ada Lovelace"


def test_parses_lessons_and_links(processor, sample_course_file):
    course, _ = processor.process_course_document(str(sample_course_file))
    assert [(l.lesson_number, l.title, l.lesson_link) for l in course.lessons] == [
        (0, "Introduction", "https://example.com/lesson0"),
        (1, "Mocks", "https://example.com/lesson1"),
        (2, "Fixtures", None),
    ]


def test_link_lines_not_in_content(processor, sample_course_file):
    _, chunks = processor.process_course_document(str(sample_course_file))
    assert chunks
    assert not any("Lesson Link:" in c.content for c in chunks)


def test_chunk_metadata(processor, sample_course_file):
    _, chunks = processor.process_course_document(str(sample_course_file))
    assert [c.lesson_number for c in chunks] == [0, 1, 2]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert all(c.course_title == "Building Testable Apps" for c in chunks)


def test_context_prefix_quirk(processor, sample_course_file):
    # Documented inconsistency (see CLAUDE.md): earlier lessons get
    # "Lesson N content:", the final lesson gets "Course <title> Lesson N content:".
    _, chunks = processor.process_course_document(str(sample_course_file))
    assert chunks[0].content.startswith("Lesson 0 content: Welcome")
    assert chunks[1].content.startswith("Lesson 1 content: Mocks")
    assert chunks[2].content.startswith("Course Building Testable Apps Lesson 2 content: Fixtures")


def test_only_first_chunk_of_earlier_lesson_gets_prefix(tmp_path):
    body = " ".join(f"Sentence number {i} is here." for i in range(30))
    doc = tmp_path / "c.txt"
    doc.write_text(
        "Course Title: T\nCourse Link: https://t\nCourse Instructor: I\n\n"
        f"Lesson 1: One\n{body}\nLesson 2: Two\n{body}\n"
    )
    _, chunks = DocumentProcessor(chunk_size=200, chunk_overlap=0).process_course_document(str(doc))

    lesson1 = [c for c in chunks if c.lesson_number == 1]
    lesson2 = [c for c in chunks if c.lesson_number == 2]
    assert len(lesson1) > 1 and len(lesson2) > 1
    assert lesson1[0].content.startswith("Lesson 1 content: ")
    assert not any(c.content.startswith("Lesson") for c in lesson1[1:])
    assert all(c.content.startswith("Course T Lesson 2 content: ") for c in lesson2)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_missing_instructor_is_none(tmp_path):
    doc = tmp_path / "c.txt"
    doc.write_text("Course Title: T\nCourse Link: https://t\n\nLesson 1: One\nSome text here.\n")
    course, _ = DocumentProcessor(800, 100).process_course_document(str(doc))
    assert course.instructor is None
    assert course.course_link == "https://t"


def test_no_lessons_falls_back_to_whole_document(tmp_path):
    doc = tmp_path / "c.txt"
    doc.write_text("Course Title: T\nCourse Link: https://t\nCourse Instructor: I\n\nJust some text. Nothing else.\n")
    course, chunks = DocumentProcessor(800, 100).process_course_document(str(doc))
    assert course.lessons == []
    assert [c.content for c in chunks] == ["Just some text. Nothing else."]
    assert chunks[0].lesson_number is None


# --- chunk_text -----------------------------------------------------------------

def sentences(n):
    return " ".join(f"This is sentence number {i:02d}." for i in range(n))


def test_chunks_respect_size():
    chunks = DocumentProcessor(chunk_size=100, chunk_overlap=0).chunk_text(sentences(20))
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_no_overlap_covers_every_sentence_once():
    text = sentences(20)
    chunks = DocumentProcessor(chunk_size=100, chunk_overlap=0).chunk_text(text)
    assert " ".join(chunks) == text


def test_consecutive_chunks_overlap():
    chunks = DocumentProcessor(chunk_size=100, chunk_overlap=40).chunk_text(sentences(20))
    for prev, nxt in zip(chunks, chunks[1:]):
        last_sentence = prev.split(". ")[-1]
        assert nxt.startswith(last_sentence.rstrip("."))


def test_overlap_adds_no_duplicate_tail_chunks():
    # Regression: the chunk that reaches the end of the text must be the last one
    text = "Welcome to the course. We will learn about testing. Testing makes code reliable."
    assert DocumentProcessor(chunk_size=800, chunk_overlap=100).chunk_text(text) == [text]


def test_last_chunk_ends_text_with_overlap():
    text = sentences(20)
    chunks = DocumentProcessor(chunk_size=100, chunk_overlap=40).chunk_text(text)
    assert chunks[-1].endswith("number 19.")
    assert not chunks[-2].endswith("number 19.")


def test_oversized_sentence_still_progresses():
    long_sentence = "A" + "a" * 300 + "."
    chunks = DocumentProcessor(chunk_size=50, chunk_overlap=0).chunk_text(f"{long_sentence} Short one.")
    assert chunks == [long_sentence, "Short one."]


def test_whitespace_normalized():
    assert DocumentProcessor(800, 0).chunk_text("One.\n\n   Two.\tThree.") == ["One. Two. Three."]


def test_empty_text():
    assert DocumentProcessor(800, 100).chunk_text("   ") == []
