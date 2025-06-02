#import "@preview/machiatto:0.2.0": *

= 代码文档

*This is a summary of what will be covered in the summary*:
#lorem(100)
#minitoc()

== A section

#lorem(100)

#def(title: lorem(5), lorem(50))

#lorem(50)

#note(lorem(50))

== Another section

#lorem(40)

#let hello-c = read("hello.c")

#code-file(
  title: "hello.c",
  file-content: hello-c,
  lang: "C",
  fill: color.aqua,
)

#lorem(20)

#terminal(
  title: "Terminal",
  ```bash
  $ clang hello.c
  $ ./a.out
  Hello, World!
  ```
)

#info-box([
  This is an informational note that highlights helpful content.
])
This is useful for code snippets, allowing you to choose the line range to show from your source file.
#code-snippet(
  title: "hello.c",
  file-content: hello-c,
  subtitle: "snippet",
  lang: "C",
  fill: color.aqua,
  to: 3,
)
