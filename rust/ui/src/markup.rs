#[derive(Debug, PartialEq, Eq)]
pub enum Inline<'a> {
    Text(&'a str),
    Bold(&'a str),
    Italic(&'a str),
    Code(&'a str),
}
#[derive(Debug, PartialEq, Eq)]
pub enum Block<'a> {
    Paragraph(Vec<Inline<'a>>),
    Heading(u8, Vec<Inline<'a>>),
    ListItem(Vec<Inline<'a>>),
    /// A list item that keeps its indentation (levels of two spaces) and its number, empty for a bullet.
    Item(usize, &'a str, Vec<Inline<'a>>),
    /// Consecutive lines starting with a vertical bar, as written.
    Table(Vec<&'a str>),
    Code {
        language: &'a str,
        text: &'a str,
        closed: bool,
    },
}
pub fn inline(mut input: &str) -> Vec<Inline<'_>> {
    let mut result = Vec::new();
    while let Some(index) = input.find(['*', '`']) {
        if index > 0 {
            result.push(Inline::Text(&input[..index]));
        }
        input = &input[index..];
        let marker = if input.starts_with("**") {
            "**"
        } else {
            &input[..1]
        };
        let rest = &input[marker.len()..];
        if let Some(end) = rest.find(marker).filter(|n| *n > 0) {
            let value = &rest[..end];
            result.push(match marker {
                "**" => Inline::Bold(value),
                "*" => Inline::Italic(value),
                _ => Inline::Code(value),
            });
            input = &rest[end + marker.len()..];
        } else {
            result.push(Inline::Text(marker));
            input = rest;
        }
    }
    if !input.is_empty() {
        result.push(Inline::Text(input));
    }
    result
}
/// Numbered items, and any item that is indented.
fn nested(line: &str) -> Option<(usize, &str, &str)> {
    let text = line.trim_start();
    let indent = line.len() - text.len();
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    if (1..=4).contains(&digits)
        && let Some(rest) = text[digits..].strip_prefix(". ")
    {
        return Some((indent.div_ceil(2), &text[..digits], rest));
    }
    let rest = text.strip_prefix("- ").or_else(|| text.strip_prefix("* "))?;
    (indent > 0).then_some((indent.div_ceil(2), "", rest))
}
pub fn parse(mut input: &str) -> Vec<Block<'_>> {
    let mut result = Vec::new();
    let mut blank = false;
    while !input.is_empty() {
        let (line, rest) = input.split_once('\n').unwrap_or((input, ""));
        input = rest;
        let after_blank = std::mem::replace(&mut blank, line.trim().is_empty());
        if let Some(language) = line.strip_prefix("```") {
            let mut end = 0;
            let mut closing = None;
            for candidate in input.split_inclusive('\n') {
                if candidate.trim_end() == "```" {
                    closing = Some(end + candidate.len());
                    break;
                }
                end += candidate.len();
            }
            result.push(Block::Code {
                language: language.trim(),
                text: &input[..end],
                closed: closing.is_some(),
            });
            input = closing.map_or("", |n| &input[n..]);
        } else if line.trim_start().starts_with('|') {
            match result.last_mut() {
                Some(Block::Table(rows)) if !after_blank => rows.push(line.trim()),
                _ => result.push(Block::Table(vec![line.trim()])),
            }
        } else if let Some((indent, number, text)) = nested(line) {
            result.push(Block::Item(indent, number, inline(text)));
        } else if !line.trim().is_empty() {
            let marks = line.bytes().take_while(|b| *b == b'#').count();
            if (1..=6).contains(&marks) && line.as_bytes().get(marks) == Some(&b' ') {
                result.push(Block::Heading(marks as u8, inline(&line[marks + 1..])));
            } else if let Some(item) = line
                .strip_prefix("- ")
                .or_else(|| line.strip_prefix("* "))
            {
                result.push(Block::ListItem(inline(item)));
            } else {
                result.push(Block::Paragraph(inline(line)));
            }
        }
    }
    result
}
