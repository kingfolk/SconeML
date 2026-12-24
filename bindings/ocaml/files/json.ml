type t =
  | Null
  | Bool of bool
  | Int of int
  | Float of float
  | String of string
  | List of t list
  | Object of (string * t) list
exception Malformed of string

let parse text =
  let length = String.length text and at = ref 0 in
  let fail message = raise (Malformed (Printf.sprintf "JSON at byte %d: %s" !at message)) in
  let peek () = if !at < length then text.[!at] else '\000' in
  let rec space () = match peek () with
    | ' ' | '\t' | '\n' | '\r' -> incr at; space ()
    | _ -> () in
  let expect c = if !at < length && text.[!at] = c then incr at else fail (Printf.sprintf "expected %c" c) in
  let word w value =
    let n = String.length w in
    if !at + n <= length && String.sub text !at n = w then (at := !at + n; value) else fail "unknown value" in
  let hex4 () =
    let digit () =
      let value = match peek () with
        | '0'..'9' as c -> Char.code c - 48
        | 'a'..'f' as c -> Char.code c - 87
        | 'A'..'F' as c -> Char.code c - 55
        | _ -> fail "expected four hex digits" in
      incr at; value in
    let a = digit () in let b = digit () in let c = digit () in let d = digit () in
    (a lsl 12) lor (b lsl 8) lor (c lsl 4) lor d in
  let string () =
    expect '"';
    let out = Buffer.create 16 in
    let rec run () =
      if !at >= length then fail "unfinished string";
      match text.[!at] with
      | '"' -> incr at
      | '\\' ->
        incr at;
        let escaped = peek () in
        incr at;
        (match escaped with
         | '"' | '\\' | '/' -> Buffer.add_char out escaped
         | 'b' -> Buffer.add_char out '\b'
         | 'f' -> Buffer.add_char out '\012'
         | 'n' -> Buffer.add_char out '\n'
         | 'r' -> Buffer.add_char out '\r'
         | 't' -> Buffer.add_char out '\t'
         | 'u' ->
           let first = hex4 () in
           let code =
             if first land 0xfc00 = 0xd800 then begin
               expect '\\'; expect 'u';
               let second = hex4 () in
               if second land 0xfc00 <> 0xdc00 then fail "unpaired surrogate";
               0x10000 + ((first land 0x3ff) lsl 10) + (second land 0x3ff)
             end else first in
           if not (Uchar.is_valid code) then fail "unpaired surrogate";
           Buffer.add_utf_8_uchar out (Uchar.of_int code)
         | _ -> fail "unknown escape");
        run ()
      | c when c < ' ' -> fail "control character in a string"
      | c -> Buffer.add_char out c; incr at; run () in
    run ();
    let s = Buffer.contents out in
    if not (String.is_valid_utf_8 s) then fail "string is not UTF-8";
    s in
  let number () =
    let start = !at in
    let digits () =
      let from = !at in
      while (match peek () with '0'..'9' -> true | _ -> false) do incr at done;
      if !at = from then fail "expected a digit" in
    if peek () = '-' then incr at;
    if peek () = '0' then incr at else digits ();
    let integer = !at in
    if peek () = '.' then (incr at; digits ());
    (match peek () with
     | 'e' | 'E' ->
       incr at;
       (match peek () with '+' | '-' -> incr at | _ -> ());
       digits ()
     | _ -> ());
    let literal = String.sub text start (!at - start) in
    match if !at = integer then int_of_string_opt literal else None with
    | Some n -> Int n
    | None -> Float (float_of_string literal) in
  let rec value depth =
    if depth > 64 then fail "too many levels";
    space ();
    let result = match peek () with
      | '{' ->
        let seen = Hashtbl.create 16 in
        Object (sequence '}' (fun () ->
          space ();
          let name = string () in
          if Hashtbl.mem seen name then fail ("duplicate name " ^ name);
          Hashtbl.add seen name ();
          space (); expect ':';
          let field = value (depth+1) in
          name,field))
      | '[' -> List (sequence ']' (fun () -> value (depth+1)))
      | '"' -> String (string ())
      | 't' -> word "true" (Bool true)
      | 'f' -> word "false" (Bool false)
      | 'n' -> word "null" Null
      | '-' | '0'..'9' -> number ()
      | _ -> fail "expected a value" in
    space ();
    result
  and sequence : 'a. char -> (unit -> 'a) -> 'a list = fun closing item ->
    incr at;
    space ();
    if peek () = closing then (incr at; [])
    else
      let rec items all =
        let all = item () :: all in
        space ();
        if peek () = ',' then (incr at; items all) else (expect closing; List.rev all) in
      items [] in
  let result = value 0 in
  if !at <> length then fail "text after the value";
  result

let quote s =
  let out = Buffer.create (String.length s + 2) in
  Buffer.add_char out '"';
  String.iter (function
    | '"' -> Buffer.add_string out "\\\""
    | '\\' -> Buffer.add_string out "\\\\"
    | c when c < ' ' -> Buffer.add_string out (Printf.sprintf "\\u%04x" (Char.code c))
    | c -> Buffer.add_char out c) s;
  Buffer.add_char out '"';
  Buffer.contents out

let member name = function
  | Object fields -> List.assoc_opt name fields
  | _ -> None
