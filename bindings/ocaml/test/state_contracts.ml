(* Training a linear model with a bias and momentum in one checked plan, whose state stays on the
   device. The product of the inputs and the weights, and so its gradients, are those of f32 or of
   f16 numbers. The state is f32 in both cases. This process runs only programs with a proof.
   Another one runs the ordinary program, and all five results must have the same bits after each
   of 200 steps. The devices are fixed for each kind of stage, or chosen from estimated times.
   Arguments: the checker, --require-metal. The other process gets `ordinary`, a backend and the
   type of the product. *)
open Scone
module V = Verified
let require b message = if not b then failwith message
let steps = 200

(* The batches take turns. All of a model have the same shapes. *)
type model = { name : string; batches : (f32 tensor * f32 tensor) array; w : f32 tensor; b : f32 tensor }
let models =
  let random = Random.State.make [|13|] in
  let tensor shape = tensor_f32 ~shape
    (Array.init (Array.fold_left ( * ) 1 shape) (fun _ -> Random.State.float random 2. -. 1.)) in
  let scaled factor x = tensor_f32 ~shape:(shape x) (Array.map (fun x -> x *. factor) (values_f32 x)) in
  let model name batches rows columns results scale =
    { name;batches=Array.init batches (fun _ -> scaled scale (tensor [|rows;columns|]),tensor [|rows;results|]);
      w=tensor [|columns;results|];b=tensor [|results|] } in
  [ (* The targets are those of the weights 2 and -3 and the bias 0.5. *)
    { name="a line"; w=tensor_f32 ~shape:[|2;1|] [|0.;0.|]; b=tensor_f32 ~shape:[|1|] [|0.|];
      batches=[|tensor_f32 ~shape:[|4;2|] [|1.;0.;0.;1.;1.;1.;2.;1.|],tensor_f32 ~shape:[|4;1|] [|2.5;-2.5;-0.5;1.5|]|] };
    model "three batches" 3 13 5 3 0.5; model "several groups of threads" 2 40 33 2 0.2 ]
let zeros x = tensor_f32 ~shape:(shape x) (Array.map (fun _ -> 0.) (values_f32 x))
let batch m k =
  let x,target = m.batches.(k mod Array.length m.batches) in
  [|"x",x;"target",target|]
let first m = [|"w",m.w;"b",m.b;"vw",zeros m.w;"vb",zeros m.b|]
let signature m = Array.map (fun (name,x) -> name,shape x) (Array.append (batch m 0) (first m))
let next = [|"w",1;"b",2;"vw",3;"vb",4|]
let line results = String.concat " " (List.concat_map (fun x ->
  List.map (Printf.sprintf "%08lx") (Array.to_list (bits x))) (Array.to_list results))

(* The types of the product. *)
let types = ["f32";"f16"]

(* A product and beside it the energy of another input. *)
let examples =
  let random = Random.State.make [|110|] in
  let tensor shape = tensor_f32 ~shape
    (Array.init (Array.fold_left ( * ) 1 shape) (fun _ -> Random.State.float random 2. -. 1.)) in
  List.map (fun (m,k,n,y) -> [|"x",tensor [|m;k|];"w",tensor [|k;n|];"y",tensor [|y|]|]) [2,2,2,3;65,40,33,1000]
let shapes inputs = Array.map (fun (name,x) -> name,shape x) inputs

(* One line for the loss and the new state after each step, and then one for each example. *)
let ordinary metal product =
  let step = if product = "f32" then
    [%scone fun x target w b vw vb ->
      let error = matmul x w + b - target in
      let loss = sum (error * error) in
      let dw, db = grad loss (w, b) in
      let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
      loss, w + vw, b + vb, vw, vb]
  else
    [%scone fun x target w b vw vb ->
      let product = matmul (to_f16 x) (to_f16 w) in
      let error = to_f32 product + b - target in
      let loss = sum (error * error) in
      let dw, db = grad loss (w, b) in
      let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
      loss, w + vw, b + vb, vw, vb] in
  List.iter (fun m ->
    let program = Kernel.compile F32 (signature m) step in
    let run,close = if not metal then execute_all ~backend:CPU program,ignore else
      let session = Session.create ~backend:Optimized program in
      Session.run_all session,(fun () -> Session.close session) in
    let state = ref (first m) in
    for k = 0 to steps-1 do
      let results = run (Array.append (batch m k) !state) in
      state := Array.map (fun (name,i) -> name,results.(i)) next;
      print_endline (line results)
    done;
    close (); close_program program) models;
  List.iter (fun inputs ->
    let program = Kernel.compile F32 (shapes inputs) [%scone fun x w y -> matmul x w, sum (y * y)] in
    print_endline (line (execute_all ~backend:(if metal then Optimized else CPU) program inputs));
    close_program program) examples

(* A checker of its own for lists that are too long for a command line. *)
let replay checker evidence =
  let input,output = Unix.open_process_args checker [|checker;"serve"|] in
  List.iteri (fun k args ->
    output_string output (String.concat " " (string_of_int k :: List.map (fun arg -> string_of_int (String.length arg)) args));
    output_char output '\n';
    List.iter (output_string output) args;
    flush output) evidence;
  close_out output;
  let answers = In_channel.input_lines input in
  require (Unix.close_process (input,output) = Unix.WEXITED 0) "the checker failed";
  answers

(* A checker that rejects while a file is there. It gets the path of the checker, a function that lets
   it reject, and one that ends this. A checker waits for the next run, so both of them end it. *)
let with_rejections checker f =
  let folder = Filename.temp_dir "scone-steps" "" in
  let file name = Filename.concat folder name in
  let script = file "checker" and flag = file "reject" and pid = file "pid" in
  Out_channel.with_open_text script (fun out -> Printf.fprintf out
    "#!/bin/sh\necho $$ > '%s'\nif [ -e '%s' ]; then read id sizes; echo \"$id inconsistent\"; exec cat > /dev/null; fi\nexec '%s' \"$@\"\n"
    pid flag (Unix.realpath checker));
  Unix.chmod script 0o700;
  let restart () =
    let pid = int_of_string (String.trim (In_channel.with_open_text pid In_channel.input_all)) in
    Unix.kill pid Sys.sigkill;
    ignore (Unix.waitpid [] pid) in
  Fun.protect ~finally:(fun () -> List.iter (fun f -> if Sys.file_exists f then Sys.remove f) [script;flag;pid]; Sys.rmdir folder)
    (fun () -> f script (fun () -> restart (); Out_channel.with_open_text flag ignore) (fun () -> restart (); Sys.remove flag);
      restart ())

let checked checker metal =
  (* All of these processes run at the same time. *)
  let start product backend =
    let channel = Unix.open_process_args_in Sys.executable_name [|Sys.executable_name;"ordinary";backend;product|] in
    fun () ->
      let lines = In_channel.input_lines channel in
      require (Unix.close_process_in channel = Unix.WEXITED 0) ("the ordinary program failed on " ^ backend);
      lines in
  let started = List.map (fun product ->
    product,start product "CPU",if metal then Some (start product "Metal") else None) types in
  let expected = List.map (fun (product,cpu,device) ->
    let lines = cpu () in
    require (List.length lines = steps * List.length models + List.length examples) "the ordinary program made too few steps";
    Option.iter (fun device -> require (device () = lines) "the ordinary program has other bits on Metal") device;
    product,Array.of_list lines) started in
  (* Each model shows the difference between the two programs. *)
  List.iteri (fun i m ->
    let last (_,lines) = lines.(i*steps+steps-1) in
    require (last (List.nth expected 0) <> last (List.nth expected 1)) (m.name ^ " has the same bits with f16")) models;
  V.require_proofs ();
  let step = function
    | "f32" -> [%verified fun x target w b vw vb ->
      let error = matmul x w + b - target in
      let loss = sum (error * error) in
      let dw, db = grad loss (w, b) in
      let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
      loss, w + vw, b + vb, vw, vb]
    | _ -> [%verified fun x target w b vw vb ->
      let product = matmul (to_f16 x) (to_f16 w) in
      let error = to_f32 product + b - target in
      let loss = sum (error * error) in
      let dw, db = grad loss (w, b) in
      let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
      loss, w + vw, b + vb, vw, vb] in
  (* With these costs a stage of the GPU takes as long as 30 numbers on the host. So each of the models
     has stages on both devices, also those that are fastest on the host. *)
  let both = V.Costs.{ stage=0.;launch=0.;command=0.;start=0.;dispatch=30.;wait=0.;buffer=0.;
    host_number=1000.;host_copy=0.;gpu_copy=0.;gpu_term=0.;tiled_term=0. } in
  let compile ?(checker=checker) ?(fuse=true) ?(reuse=true) place signature source = match place with
    | `Fixed (map,reduce) -> V.compile_source ~checker ~map ~reduce ~fuse ~reuse F32 signature source
    | `Automatic costs -> V.compile_automatic ~checker ?costs ~fuse ~reuse F32 signature source in
  let train ?checker ?fuse ?reuse place product m f =
    let plan = compile ?checker ?fuse ?reuse place (signature m) (step product) in
    if metal && place = `Automatic (Some both) then
      List.iter (fun device -> require (Array.exists (fun (s : V.stage) -> s.device = device) (V.stages plan))
        (m.name ^ " uses only one device")) V.[Host;GPU];
    Fun.protect ~finally:(fun () -> V.close plan) (fun () ->
      let state = V.State.create plan ~next (first m) in
      Fun.protect ~finally:(fun () -> V.State.close state) (fun () -> f state)) in
  let state_of state = Array.map snd (V.State.read state) in
  (* The line of a step without its loss. *)
  let only_state line = String.sub line 9 (String.length line-9) in
  let models_of f (product,lines) =
    List.iteri (fun i m -> f product (Array.sub lines (i*steps) steps) i m) models in
  let each_model f = List.iter (models_of f) expected in

  (* All five results after each step, for all placements and both ways to share stages and
     buffers. The placements and both types run at the same time, since most of their time is waiting. *)
  let fixed = List.map (fun devices -> `Fixed devices)
    (if metal then V.[Host,Host;GPU,GPU;GPU,Host;Host,GPU] else V.[Host,Host]) in
  let places = fixed @ [`Automatic None;`Automatic (Some both)] in
  let choices = [true,true;true,false;false,true;false,false] in
  let all_steps place = models_of (fun product lines i m -> List.iter (fun (fuse,reuse) -> train ~fuse ~reuse place product m (fun state ->
    for k = 0 to steps-1 do
      let loss = V.State.step state (batch m k) in
      require (line (Array.append loss (state_of state)) = lines.(k))
        (Printf.sprintf "%s in %s differs after step %d" m.name product (k+1))
    done;
    if i = 0 then
      let state = Array.map values_f32 (state_of state) in
      require (Array.for_all2 (fun a b -> Float.abs (a -. b) < 1e-2) [|2.;-3.;0.5|] (Array.append state.(0) state.(1)))
        "the model did not learn")) choices) in
  List.iter Domain.join (List.concat_map (fun place ->
    List.map (fun lines -> Domain.spawn (fun () -> all_steps place lines)) expected) places);
  List.iteri (fun i inputs ->
    let _,lines = List.hd expected in
    List.iter (fun place -> List.iter (fun (fuse,reuse) ->
      let plan = compile ~fuse ~reuse place (shapes inputs)
        [%verified fun x w y -> let product = matmul x w in let energy = sum (y * y) in product, energy] in
      Fun.protect ~finally:(fun () -> V.close plan) (fun () ->
        require (line (V.execute_all plan inputs) = lines.(steps * List.length models + i)) "the product or the energy differs"))
      choices) places) examples;

  (* A rejected step leaves the bits of all four parts of the state. Then the same step can be done
     again, and the training goes on as if nothing had been rejected. *)
  with_rejections checker (fun script start stop ->
    List.iter (fun place -> each_model (fun product lines _ m -> train ~checker:script place product m (fun state ->
      let before = ref (line (Array.map snd (first m))) in
      let evidence = List.init 6 (fun k ->
        if k mod 2 = 0 then begin
          start ();
          (match V.State.step state (batch m k) with
           | exception Invalid_argument reason ->
             require (String.starts_with ~prefix:"independent checker rejected" reason) reason
           | _ -> failwith "a rejected step gave results");
          require (line (state_of state) = !before) (Printf.sprintf "%s in %s: rejected step %d changed the state" m.name product (k+1));
          stop ()
        end;
        let loss,evidence = V.State.step_with_evidence state (batch m k) in
        require (line (Array.append loss (state_of state)) = lines.(k)) "a step after a rejected one differs";
        before := only_state lines.(k);
        evidence) in
      require (replay checker [V.State.join evidence] = ["0 steps accepted"]) "the accepted steps do not fit together"))) places);

  (* On the device alone and on both, with a look at the state only after the last step. *)
  let alone = `Fixed (if metal then V.(GPU,GPU) else V.(Host,Host)) in
  List.iter (fun place -> each_model (fun product lines _ m ->
    let evidence = train place product m (fun state ->
      let evidence = List.init steps (fun k ->
        let loss,evidence = V.State.step_with_evidence state (batch m k) in
        require (line loss = String.sub lines.(k) 0 8) "a loss differs";
        evidence) in
      require (line (state_of state) = only_state lines.(steps-1)) (m.name ^ ": the state at the end differs");
      evidence) in
    (* The host writes the batch and reads the loss. Before the first step it also writes the
       state, and never again. *)
    if metal && place = alone then List.iteri (fun k step ->
      let transfers = List.filter_map (fun event -> match String.split_on_char ':' event with
        | "w" :: slot :: _ -> Some ("write " ^ slot)
        | "r" :: _ :: bytes :: _ -> Some ("read " ^ bytes)
        | "t" :: slot :: _ -> Some ("take " ^ slot)
        | _ -> None) (String.split_on_char ',' (List.nth step 5)) in
      require (transfers = (if k = 0 then List.init 6 (fun slot -> Printf.sprintf "write %d" slot)
          else ["take 2";"take 3";"take 4";"take 5";"write 0";"write 1"]) @ ["read 4"])
        (Printf.sprintf "%s: transfers of step %d: %s" m.name (k+1) (String.concat ", " transfers))) evidence;
    (* All steps again, and then without one, in another order, and with a step that takes the
       state from before the last one. *)
    let step = Array.of_list evidence in
    let list f = V.State.join (List.init steps (fun k -> step.(f k))) in
    let missing = V.State.join (List.filteri (fun k _ -> k <> 100) evidence) in
    let swapped = list (fun k -> if k = 100 then 101 else if k = 101 then 100 else k) in
    let twice = V.State.join (evidence @ [step.(steps-1)]) in
    let numbers k = List.nth step.(k) 3 in
    let stale = List.mapi (fun i arg -> if i = 3 then numbers 99 else arg) step.(100) in
    let answers = replay checker [list Fun.id;missing;swapped;twice;step.(100);stale] in
    let bad = "inconsistent plan or queue trace" in
    require (answers = List.mapi (Printf.sprintf "%d %s") ["steps accepted";bad;bad;bad;"steps accepted";bad])
      (String.concat "; " answers))) [alone;`Automatic (Some both)];
  Printf.printf "Checked training with a state: %d steps of %d models in %s have the five results of the ordinary program, for %d plans each\n"
    steps (List.length models) (String.concat " and " types) (List.length places * List.length choices)

let () = match Sys.argv with
  | [|_;"ordinary";backend;product|] -> ordinary (backend = "Metal") product
  | _ -> checked Sys.argv.(1) (Array.mem "--require-metal" Sys.argv)
